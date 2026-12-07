# wisconsin_dnr.py
"""Wisconsin raw imagery source: WI DNR "EN_Image_Basemap_Latest_Leaf_Off"
dynamic ImageServer. Used only for state "WI" (dispatched via
utils.imagery_sources).

Service: https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off/ImageServer
Index:   https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off_Index/MapServer/0

Public (no token), natural-color (3-band U8) spring leaf-off imagery assembled
from WROC 2018-2025 county acquisitions plus Door County 2021. The service is
one seamless mosaic stored in EPSG:3071 (NAD83(HARN) / WTM, meters) with a
single acquisition per county, so there's nothing to choose between: the
companion index layer gives each county's year and native resolution
(3/6/9/12 inch). 12-inch counties are still fetched at 0.5 ft (upsampled) with a
warning; the higher-resolution WROC county data isn't public.

What we fetch (measured 2026-12-07: ~0.3 Mpx/s per request, 3.5 Mpx/s at
16 concurrent, 7.6 Mpx/s at 48, i.e. latency-bound):
- RGB, lossless LZW, requested directly in the state's canonical CRS
  (EPSG:2929, feet) at 0.5 ft. The server reprojects from WTM, so tiles sit
  on the canonical chip grid and chip prep doesn't resample again.
- Mask-aware: a 5000 ft tile grid; only BLOCK_FT blocks within MASK_BUFFER_FT
  of the NHD mask AND touching the county (plus COUNTY_BUFFER_FT) are fetched.
  Pixels outside the buffered county are set to NoData so a neighbor's imagery
  isn't fetched twice. Sparse GeoTIFFs list their filled blocks in
  VALID_WINDOWS, as for IL/OH.
- EPSG:2929 has negative northings south of ~43.8N; tile names carry signed
  kft coordinates.
"""

from __future__ import annotations

import functools
import io
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from utils import states
from utils.common import ensure_dir, make_session, safe_name

_BASE = "https://dnrmaps.wi.gov/arcgis_image/rest/services/DW_Imagery"
SERVICE_URL = f"{_BASE}/EN_Image_Basemap_Latest_Leaf_Off/ImageServer"
INDEX_URL = f"{_BASE}/EN_Image_Basemap_Latest_Leaf_Off_Index/MapServer/0"
STATE = "WI"

TILE_FT = 5000
RES_FT = 0.5
TILE_PX = int(TILE_FT / RES_FT)            # 10000
BLOCK_FT = 1000                            # fetch unit; 5 x 5 per tile
BLOCK_PX = int(BLOCK_FT / RES_FT)          # 2000 (< service max 4100)
BLOCKS_PER_SIDE = TILE_FT // BLOCK_FT
INTERNAL_TILE_PX = 400                     # divides BLOCK_PX, multiple of 16
MASK_BUFFER_FT = 300                       # > one 256 ft inference window
COUNTY_BUFFER_FT = 300                     # context past the county line
INTERPOLATION = "RSP_BilinearInterpolation"  # server-side WTM -> state plane warp

# Counties coarser than this are fetched anyway, with a warning.
TARGET_RES_IN = 6.0

# The DNR server is a shared public host; throughput still scaled ~linearly
# at 48 concurrent requests. Override with $WI_DNR_CONCURRENCY.
CONCURRENCY_ENV = "WI_DNR_CONCURRENCY"
MAX_CONCURRENT_REQUESTS = 32

REQUEST_TIMEOUT = (15, 300)
ATTEMPTS = 9

_RES_RE = re.compile(r"([\d.]+)\s*inch", re.I)


def _backoff(attempt: int) -> None:
    time.sleep(min(60, 15 * (attempt + 1)))


def _concurrency_cap() -> int:
    v = os.environ.get(CONCURRENCY_ENV, "").strip()
    return max(1, int(v)) if v else MAX_CONCURRENT_REQUESTS


def _canonical_epsg() -> int:
    from pyproj import CRS

    return CRS.from_user_input(states.require_canonical_crs(STATE)).to_epsg()


@dataclass(frozen=True)
class CountyImagery:
    index_name: str     # COUNTY_NAME in the DNR index (e.g. "Saint Croix")
    year: int
    res_in: float       # native resolution, inches
    source_format: str
    coverage: float     # fraction of the county polygon covered by this index polygon


@dataclass(frozen=True)
class TileJob:
    epsg: int
    xmin: float  # feet, on the 5000 ft grid
    ymin: float

    @property
    def filename(self) -> str:
        return f"wi_{self.epsg}_{int(self.xmin) // 1000}_{int(self.ymin) // 1000}.tif"

    def block_bounds(self, row: int, col: int) -> Tuple[float, float, float, float]:
        """Bounds of block (row, col); row 0 is the top (north) row."""
        x0 = self.xmin + col * BLOCK_FT
        y1 = self.ymin + TILE_FT - row * BLOCK_FT
        return x0, y1 - BLOCK_FT, x0 + BLOCK_FT, y1


# ---------------- HTTP ----------------

def _request_json(session: requests.Session, method: str, url: str, **kw) -> Dict:
    last: Optional[Exception] = None
    for attempt in range(ATTEMPTS):
        try:
            r = session.request(method, url, timeout=REQUEST_TIMEOUT, **kw)
            r.raise_for_status()
            js = r.json()
            if "error" in js:
                raise RuntimeError(f"{url}: {js['error']}")
            return js
        except (requests.RequestException, ValueError, RuntimeError) as e:
            last = e
            print(f"  ↻ WI DNR retry {attempt + 1}/{ATTEMPTS} ({type(e).__name__}: {str(e)[:200]})", flush=True)
            _backoff(attempt)
    raise RuntimeError(f"WI DNR request failed after {ATTEMPTS} attempts: {last}")


# ---------------- county / mask geometry ----------------

def _county_geometry(county: str):
    """Exact county polygon (EPSG:4269)."""
    import geopandas as gpd

    from utils.county_boundaries import get_county_boundary_path

    cfg = states.get_state(STATE)
    gdf = gpd.read_file(get_county_boundary_path(county, state_fips=cfg.fips)).to_crs(4269)
    return gdf.geometry.union_all()


def _ensure_nhd_mask_local() -> Path:
    path = states.nhd_mask_path(STATE)
    if not path.exists():
        import boto3

        prefix = states.s3_nhd_mask_prefix(STATE) + "/"
        dest = states.nhd_mask_dir(STATE)
        dest.mkdir(parents=True, exist_ok=True)
        s3 = boto3.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=states.S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                name = obj["Key"][len(prefix):]
                if name and "/" not in name:
                    s3.download_file(states.S3_BUCKET, obj["Key"], str(dest / name))
    if not path.exists():
        raise FileNotFoundError(
            f"WI NHD mask not found at {path} or in {states.s3_uri(states.s3_nhd_mask_prefix(STATE))}/ - "
            f"upload nhd_mask_wi.* there first (the WI fetcher is mask-aware only; a whole-state "
            f"fetch would take ~9 days)"
        )
    return path


@functools.lru_cache(maxsize=1)
def _nhd_mask():
    import geopandas as gpd

    return gpd.read_file(_ensure_nhd_mask_local())


def _mask_near(area, epsg: int):
    """NHD mask within MASK_BUFFER_FT + one tile of `area` (a geometry in
    `epsg`), reprojected to `epsg` and prepared; None if empty."""
    import geopandas as gpd
    import shapely

    gdf = _nhd_mask()
    xmin, ymin, xmax, ymax = area.bounds
    m = MASK_BUFFER_FT + TILE_FT
    query = gpd.GeoSeries([shapely.box(xmin - m, ymin - m, xmax + m, ymax + m)], crs=epsg).to_crs(gdf.crs)
    idx = gdf.sindex.query(query.iloc[0], predicate="intersects")
    if len(idx) == 0:
        return None
    near = gdf.geometry.iloc[idx].to_crs(epsg).force_2d().make_valid().union_all()
    if near.is_empty:
        return None
    shapely.prepare(near)
    return near


# ---------------- county imagery lookup ----------------

def _parse_res_in(text: str) -> float:
    m = _RES_RE.search(str(text))
    if not m:
        raise ValueError(f"unparseable AIRPHOTO_RESOLUTION {text!r}")
    return float(m.group(1))


def county_imagery(county: str, session: Optional[requests.Session] = None,
                   county_geom=None) -> CountyImagery:
    """Year/resolution of the county's imagery from the DNR index, matched
    spatially by largest overlap (index names differ from TIGER, e.g. "Saint
    Croix"; Great Lakes counties' TIGER polygons include open water, so
    coverage can be well under 100%)."""
    import geopandas as gpd
    import shapely

    session = session or make_session()
    county_geom = county_geom if county_geom is not None else _county_geometry(county)
    xmin, ymin, xmax, ymax = county_geom.bounds
    js = _request_json(session, "GET", f"{INDEX_URL}/query", params={
        "geometry": f"{xmin},{ymin},{xmax},{ymax}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4269,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "COUNTY_NAME,AIRPHOTO_YEAR,AIRPHOTO_RESOLUTION,AIRPHOTO_FORMAT",
        "returnGeometry": "true",
        "outSR": 4269,
        "f": "json",
    })
    county_ea = gpd.GeoSeries([county_geom], crs=4269).to_crs(5070).iloc[0]
    best: Optional[CountyImagery] = None
    for f in js.get("features", []):
        a = f["attributes"]
        fp = shapely.union_all([shapely.Polygon(r).buffer(0) for r in f["geometry"]["rings"]])
        fp_ea = gpd.GeoSeries([fp], crs=4269).to_crs(5070).iloc[0]
        cov = fp_ea.intersection(county_ea).area / county_ea.area
        if best is None or cov > best.coverage:
            best = CountyImagery(str(a["COUNTY_NAME"]), int(a["AIRPHOTO_YEAR"]),
                                 _parse_res_in(a["AIRPHOTO_RESOLUTION"]), str(a["AIRPHOTO_FORMAT"]), cov)
    if best is None or best.coverage <= 0:
        raise RuntimeError(f"WI/{county}: no DNR index polygon overlaps this county")
    return best


# ---------------- tiling ----------------

def county_tiles(epsg: int, area) -> List[TileJob]:
    """5000 ft grid tiles touching `area`."""
    import shapely

    xmin, ymin, xmax, ymax = area.bounds
    jobs = []
    for x in range(math.floor(xmin / TILE_FT), math.ceil(xmax / TILE_FT)):
        for y in range(math.floor(ymin / TILE_FT), math.ceil(ymax / TILE_FT)):
            box = shapely.box(x * TILE_FT, y * TILE_FT, (x + 1) * TILE_FT, (y + 1) * TILE_FT)
            if area.intersects(box):
                jobs.append(TileJob(epsg, float(x * TILE_FT), float(y * TILE_FT)))
    return jobs


def needed_blocks(job: TileJob, mask, area) -> List[Tuple[int, int]]:
    """(row, col) blocks of `job` touching `area` and within MASK_BUFFER_FT of the mask."""
    import numpy as np
    import shapely

    if mask is None:
        return []
    cells = [(r, c) for r in range(BLOCKS_PER_SIDE) for c in range(BLOCKS_PER_SIDE)]
    blocks = np.array([shapely.box(*job.block_bounds(r, c)) for r, c in cells])
    b = MASK_BUFFER_FT
    buffered = np.array([shapely.box(x0 - b, y0 - b, x1 + b, y1 + b)
                         for x0, y0, x1, y1 in (job.block_bounds(r, c) for r, c in cells)])
    hits = shapely.intersects(area, blocks) & shapely.intersects(mask, buffered)
    return [cell for cell, hit in zip(cells, hits) if hit]


# ---------------- tile download ----------------

def _tile_tags(img: CountyImagery, county: str) -> Dict[str, str]:
    return {
        "WI_DNR_IMAGERY_YEAR": str(img.year),
        "WI_DNR_NATIVE_RES_IN": f"{img.res_in:g}",
        "WI_DNR_COUNTY": county,
        "WI_DNR_INTERPOLATION": INTERPOLATION,
        "WI_DNR_BLOCK_FT": str(BLOCK_FT),
        "WI_DNR_MASK_BUFFER_FT": str(MASK_BUFFER_FT),
        "WI_DNR_COUNTY_BUFFER_FT": str(COUNTY_BUFFER_FT),
    }


def _is_complete_tile(path: Path, job: TileJob, img: CountyImagery, county: str) -> bool:
    """True if `path` was fully written by this fetcher with the same settings
    (files are only renamed into place after every block)."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            tags = ds.tags()
            return (
                ds.width == TILE_PX and ds.height == TILE_PX and ds.count == 3
                and ds.crs is not None and ds.crs.to_epsg() == job.epsg
                and abs(ds.bounds.left - job.xmin) < 1e-6 and abs(ds.bounds.bottom - job.ymin) < 1e-6
                and bool(tags.get("VALID_WINDOWS"))
                and all(tags.get(k) == v for k, v in _tile_tags(img, county).items())
            )
    except Exception:
        return False


def _export_block(session: requests.Session, job: TileJob, row: int, col: int):
    """Fetch one block as a (3, BLOCK_PX, BLOCK_PX) uint8 array."""
    import numpy as np
    from rasterio.io import MemoryFile

    bbox = job.block_bounds(row, col)
    params = {
        "bbox": ",".join(f"{v:.1f}" for v in bbox),
        "bboxSR": job.epsg,
        "imageSR": job.epsg,
        "size": f"{BLOCK_PX},{BLOCK_PX}",
        "format": "tiff",
        "compression": "LZ77",  # lossless
        "pixelType": "U8",
        "interpolation": INTERPOLATION,
        "f": "json",
    }
    shape = (3, BLOCK_PX, BLOCK_PX)

    last: Optional[Exception] = None
    for attempt in range(ATTEMPTS):
        try:
            js = _request_json(session, "GET", f"{SERVICE_URL}/exportImage", params=params)
            ext = js.get("extent", {})
            if "href" not in js or (js.get("width"), js.get("height")) != (BLOCK_PX, BLOCK_PX) or any(
                abs(ext.get(k, float("nan")) - v) > 1e-6
                for k, v in zip(("xmin", "ymin", "xmax", "ymax"), bbox)
            ):
                raise RuntimeError(f"unexpected exportImage response: {js}")

            f = session.get(js["href"], timeout=REQUEST_TIMEOUT)
            f.raise_for_status()
            if f.content[:4] not in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError(f"not a TIFF (content-type {f.headers.get('content-type')})")
            with MemoryFile(io.BytesIO(f.content)) as mem, mem.open() as ds:
                arr = ds.read()
            if arr.shape != shape or arr.dtype != np.uint8:
                raise RuntimeError(f"unexpected block array {arr.shape} {arr.dtype}")
            # GDAL nodata is per band: lift zero channels of real pixels to 1
            # so e.g. (3, 2, 0) doesn't render blue as NoData.
            arr[(arr == 0) & arr.any(axis=0)] = 1
            return arr
        except (requests.RequestException, ValueError, RuntimeError, OSError) as e:
            last = e
            print(f"  ↻ {job.filename} block r{row}c{col} retry {attempt + 1}/{ATTEMPTS} "
                  f"({type(e).__name__}: {str(e)[:200]})", flush=True)
            _backoff(attempt)
    raise RuntimeError(f"{job.filename} block r{row}c{col}: {last}")


def _valid_window(job: TileJob, row: int, col: int, area) -> str:
    """VALID_WINDOWS entry for block (row, col): the pixel bbox of the block's
    part of `area`, so clipped-away margins don't claim chip cells."""
    import shapely

    x0, y0, x1, y1 = job.block_bounds(row, col)
    part = shapely.intersection(area, shapely.box(x0, y0, x1, y1))
    c0, r0 = col * BLOCK_PX, row * BLOCK_PX
    if part.is_empty:
        return f"{c0},{r0},{BLOCK_PX},{BLOCK_PX}"
    px0, py0, px1, py1 = part.bounds
    left = max(0, math.floor((px0 - x0) / RES_FT))
    right = min(BLOCK_PX, math.ceil((px1 - x0) / RES_FT))
    top = max(0, math.floor((y1 - py1) / RES_FT))
    bottom = min(BLOCK_PX, math.ceil((y1 - py0) / RES_FT))
    return f"{c0 + left},{r0 + top},{max(1, right - left)},{max(1, bottom - top)}"


def _clip_to_area(arr, job: TileJob, row: int, col: int, area) -> None:
    """Zero (NoData) pixels of block (row, col) outside `area`, in place.
    `area` must not be shared across threads: GEOS builds prepared geometry
    indexes lazily, and concurrent use segfaults."""
    import shapely
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    x0, y0, x1, y1 = job.block_bounds(row, col)
    box = shapely.box(x0, y0, x1, y1)
    if area.contains(box):
        return
    outside = geometry_mask([area.intersection(box)], out_shape=arr.shape[1:],
                            transform=from_origin(x0, y1, RES_FT, RES_FT))
    arr[:, outside] = 0


def download_tile(
    session: requests.Session, job: TileJob, blocks: List[Tuple[int, int]], dest_dir: Path,
    county: str, img: CountyImagery, area,
) -> str:
    """Fetch `blocks` of one tile into a sparse GeoTIFF dest_dir/job.filename.
    `area` is this tile's own (unprepared) part of the buffered county.
    Returns downloaded|skipped|failed."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    dest = dest_dir / job.filename
    if dest.exists():
        if _is_complete_tile(dest, job, img, county):
            return "skipped"
        dest.unlink()

    profile = {
        "driver": "GTiff",
        "width": TILE_PX,
        "height": TILE_PX,
        "count": 3,
        "dtype": "uint8",
        "nodata": 0,
        "crs": CRS.from_epsg(job.epsg),
        "transform": from_origin(job.xmin, job.ymin + TILE_FT, RES_FT, RES_FT),
        "tiled": True,
        "blockxsize": INTERNAL_TILE_PX,
        "blockysize": INTERNAL_TILE_PX,
        "compress": "DEFLATE",
        "predictor": 2,
        "interleave": "pixel",
        "photometric": "RGB",
        "sparse_ok": True,
        "BIGTIFF": "IF_SAFER",
    }
    tmp = dest.with_name(dest.name + f".part{threading.get_ident()}")
    try:
        with rasterio.open(tmp, "w", **profile) as out:
            out.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
            out.update_tags(**_tile_tags(img, county), VALID_WINDOWS=";".join(
                _valid_window(job, r, c, area) for r, c in blocks))
            for r, c in blocks:
                arr = _export_block(session, job, r, c)
                _clip_to_area(arr, job, r, c, area)
                out.write(arr, window=Window(c * BLOCK_PX, r * BLOCK_PX, BLOCK_PX, BLOCK_PX))
        os.replace(tmp, dest)
        return "downloaded"
    except Exception as e:
        print(f"  ✗ {job.filename}: {e}", flush=True)
        return "failed"
    finally:
        tmp.unlink(missing_ok=True)


# ---------------- public api ----------------

def download_6in_tiles(
    county: str,
    dest_dir: Path,
    max_workers: int = MAX_CONCURRENT_REQUESTS,
    imagery_year: Optional[int] = None,
) -> Dict:
    """Download a Wisconsin county's RGB leaf-off imagery at 0.5 ft near the
    NHD mask into `dest_dir` (one sparse GeoTIFF per 5000 ft grid tile in the
    canonical CRS).

    The service holds one acquisition per county, so `imagery_year` can only
    confirm it (a mismatch raises). `max_workers` is ignored (it is sized for
    the CPU stages): request concurrency is MAX_CONCURRENT_REQUESTS or
    $WI_DNR_CONCURRENCY. Returns download stats ('year', 'failed', ...),
    matching indiana_cogs.download_6in_tiles.
    """
    import geopandas as gpd
    import shapely

    s = make_session()
    dest_dir = Path(dest_dir)
    ensure_dir(dest_dir)
    epsg = _canonical_epsg()

    county_geom = _county_geometry(county)
    img = county_imagery(county, s, county_geom)
    if imagery_year is not None and imagery_year != img.year:
        raise ValueError(f"WI/{county}: pinned imagery year {imagery_year}, but the DNR service only has "
                         f"{img.year} for this county")
    print(f"WI/{county}: DNR leaf-off {img.year}, native {img.res_in:g}-inch {img.source_format} "
          f"(index '{img.index_name}', covers {100 * img.coverage:.1f}% of the county), "
          f"fetched at {RES_FT} ft in EPSG:{epsg}", flush=True)
    if img.res_in > TARGET_RES_IN:
        print(f"  ⚠ WI/{county}: native imagery is {img.res_in:g}-inch, coarser than the 6-inch the model "
              f"was trained on - it is upsampled to 0.5 ft; expect weaker detections", flush=True)

    area = (gpd.GeoSeries([county_geom], crs=4269).to_crs(epsg).iloc[0].buffer(COUNTY_BUFFER_FT))
    shapely.prepare(area)

    tiles = county_tiles(epsg, area)
    mask = _mask_near(area, epsg)
    jobs = [(t, b) for t in tiles if (b := needed_blocks(t, mask, area))]
    n_blocks = sum(len(b) for _, b in jobs)
    print(f"WI/{county}: {len(tiles)} grid tiles; {len(jobs)} near the NHD mask, "
          f"{n_blocks}/{len(tiles) * BLOCKS_PER_SIDE ** 2} blocks to fetch", flush=True)

    # Drop this fetcher's tiles that aren't part of the current job set so
    # they don't leak into the mosaic.
    wanted = {j.filename for j, _ in jobs}
    for stale in dest_dir.glob("wi_*.tif"):
        if stale.name not in wanted:
            print(f"  removing stale raw tile {stale.name}", flush=True)
            stale.unlink()

    workers = _concurrency_cap()
    downloaded = skipped = failed = 0
    failed_files: List[Tuple[str, str]] = []
    desc = f"{safe_name(county.strip())} WI{img.year}"
    t0 = time.time()
    fetched_blocks = 0

    with tqdm(total=len(jobs), unit="tile", desc=desc) as pbar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # per-tile clip areas, built here so worker threads never share a geometry
            futures = {
                pool.submit(download_tile, s, job, blocks, dest_dir, county, img,
                            shapely.intersection(area, shapely.box(
                                job.xmin, job.ymin, job.xmin + TILE_FT, job.ymin + TILE_FT))): (job, blocks)
                for job, blocks in jobs
            }
            for fut in as_completed(futures):
                job, blocks = futures[fut]
                try:
                    res = fut.result()
                except Exception:
                    res = "failed"
                if res == "downloaded":
                    downloaded += 1
                    fetched_blocks += len(blocks)
                elif res == "skipped":
                    skipped += 1
                else:
                    failed += 1
                    failed_files.append((job.filename, f"WI DNR {img.year}"))
                pbar.update(1)
                dt = max(time.time() - t0, 1e-6)
                pbar.set_postfix({"dl": downloaded, "skip": skipped, "fail": failed,
                                  "Mpx/s": f"{fetched_blocks * BLOCK_PX ** 2 / dt / 1e6:.1f}"})

    elapsed = time.time() - t0
    if fetched_blocks:
        print(f"WI/{county}: fetched {fetched_blocks} blocks in {elapsed / 60:.1f} min "
              f"({fetched_blocks * BLOCK_PX ** 2 / elapsed / 1e6:.1f} Mpx/s at {workers} concurrent)", flush=True)
    if failed_files:
        print(f"\n⚠ WARNING: {len(failed_files)}/{len(jobs)} raw tile download(s) FAILED for "
              f"WI/{county} - re-run to retry (completed tiles are skipped):")
        for name, src in failed_files:
            print(f"    - {name}  <-  {src}")

    return {
        "county": county,
        "year": img.year,
        "year_source": "DNR leaf-off index",
        "native_res_in": img.res_in,
        "output_dir": str(dest_dir),
        "native_epsgs": [epsg],
        "source_tiles": len(tiles),
        "blocks": n_blocks,
        "total": len(jobs),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "failed_files": failed_files,
        "elapsed_s": elapsed,
    }
