# ohio_osip.py
"""Ohio raw imagery source: OGRIP "Ohio Statewide Imagery Program" (OSIP),
most-current statewide imagery dynamic ImageServer. Used only for state "OH"
(dispatched via utils.imagery_sources).

https://maps.ohio.gov/portal/apps/sites/?#/ogrip/datasets/6e37b46203f84019ac544c4972978721/about
Service: https://maps.ohio.gov/image/rest/services/osip_most_current/ImageServer

Source layout: one raster per county acquisition, not a tile grid. Active
(Category=1) rasters are named like "woo_2025", "har_2024_3in",
"COLUMBUS_2025"; years range 2017-2026 and native pixel sizes are 6, 3, 1.5
or 1 inch. Each raster is natively EPSG:3753 (Ohio North ftUS) or EPSG:3754
(Ohio South ftUS). There are also partial city/area overlays (Mansfield,
Dublin, Avon, part of Logan, ...) and inactive superseded rasters.

Per county, exactly ONE raster is used: the newest active raster that covers
(nearly) all of the county, chosen by footprint overlap (Lake Erie counties'
TIGER polygons include open water, so coverage is relative to the best
raster's). Partial overlays are ignored, so each county has one consistent
year and no seams. `imagery_year` (from training_county_imagery_years.csv)
overrides the choice.

What we fetch (the server manages ~10-15 Mpx/s in aggregate):
- RGB (the service never returns NIR), lossless LZW.
- At 0.5 ft in the raster's native CRS. For 3-inch and finer rasters the
  server returns its pre-built 6-inch overview (~2x2 average); requesting
  native resolution would be 4-16x the transfer.
- Mask-aware: a 5000 ft tile grid in the raster's native CRS; only BLOCK_FT
  blocks within MASK_BUFFER_FT of the NHD mask AND touching the county (plus
  COUNTY_BUFFER_FT) are fetched. Pixels outside the buffered county are set
  to NoData, so a neighboring county's imagery (another year) isn't fetched
  twice and border chips mostly see each county's own raster. Sparse
  GeoTIFFs list their filled blocks in VALID_WINDOWS, as for IL.
- Each block is an `exportImage` locked to the chosen raster
  (esriMosaicLockRaster); pixels outside the raster are 0 (NoData).
"""

from __future__ import annotations

import functools
import io
import json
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

SERVICE_URL = "https://maps.ohio.gov/image/rest/services/osip_most_current/ImageServer"
STATE = "OH"
NATIVE_EPSGS = (3753, 3754)

TILE_FT = 5000
RES_FT = 0.5
TILE_PX = int(TILE_FT / RES_FT)            # 10000
BLOCK_FT = 1000                            # fetch unit; 5 x 5 per tile
BLOCK_PX = int(BLOCK_FT / RES_FT)          # 2000 (< service max 4100)
BLOCKS_PER_SIDE = TILE_FT // BLOCK_FT
INTERNAL_TILE_PX = 400                     # divides BLOCK_PX, multiple of 16
MASK_BUFFER_FT = 300                       # > one 256 ft inference window
COUNTY_BUFFER_FT = 300                     # context past the county line

# A raster qualifies as "covering the county" if it covers at least this
# fraction of what the best-covering raster does.
MIN_RELATIVE_COVERAGE = 0.98

# The OGRIP server is shared; total concurrent requests are capped here
# regardless of the pipeline-wide max_workers. Override with $OSIP_CONCURRENCY.
CONCURRENCY_ENV = "OSIP_CONCURRENCY"
MAX_CONCURRENT_REQUESTS = 16

REQUEST_TIMEOUT = (15, 300)
# Rides out a ~9 min OSIP outage (a 2026-11-30 "Service not found" spell
# lasted >5 min and aborted the statewide driver at 6 attempts).
ATTEMPTS = 9

_YEAR_RE = re.compile(r"(?:^|_)((?:19|20)\d{2})(?:_|$)")


def _backoff(attempt: int) -> None:
    time.sleep(min(60, 15 * (attempt + 1)))


def _concurrency_cap() -> int:
    v = os.environ.get(CONCURRENCY_ENV, "").strip()
    return int(v) if v else MAX_CONCURRENT_REQUESTS


@dataclass(frozen=True)
class Raster:
    object_id: int
    name: str
    year: int
    epsg: int
    native_res_ft: float
    coverage: float  # fraction of the county polygon covered by the footprint


@dataclass(frozen=True)
class TileJob:
    raster: Raster
    xmin: float  # native feet, on the 5000 ft grid
    ymin: float

    @property
    def filename(self) -> str:
        return f"oh_{self.raster.epsg}_{int(self.xmin) // 1000:04d}{int(self.ymin) // 1000:04d}.tif"

    def block_bounds(self, row: int, col: int) -> Tuple[float, float, float, float]:
        """Native-CRS bounds of block (row, col); row 0 is the top (north) row."""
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
            print(f"  ↻ OSIP retry {attempt + 1}/{ATTEMPTS} ({type(e).__name__}: {str(e)[:200]})", flush=True)
            _backoff(attempt)
    raise RuntimeError(f"OSIP request failed after {ATTEMPTS} attempts: {last}")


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
        raise FileNotFoundError(f"OH NHD mask not found at {path} (or in S3)")
    return path


@functools.lru_cache(maxsize=1)
def _nhd_mask():
    """GeoDataFrame of the OH NHD mask polygons (~95k features)."""
    import geopandas as gpd

    return gpd.read_file(_ensure_nhd_mask_local())


def _mask_near(area_native, epsg: int):
    """NHD mask within MASK_BUFFER_FT + one tile of `area_native` (a geometry in
    `epsg`), reprojected to `epsg` and prepared; None if empty."""
    import geopandas as gpd
    import shapely

    gdf = _nhd_mask()
    xmin, ymin, xmax, ymax = area_native.bounds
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


# ---------------- raster selection ----------------

def _esri_polygon(geom) -> Dict:
    from shapely.geometry import mapping

    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    rings = []
    for p in polys:
        rings.append([list(c) for c in mapping(p.exterior)["coordinates"]])
        rings.extend([list(c) for c in mapping(i)["coordinates"]] for i in p.interiors)
    return {"rings": rings, "spatialReference": {"wkid": 4269}}


def _raster_year(name: str) -> Optional[int]:
    m = _YEAR_RE.search(name)
    return int(m.group(1)) if m else None


def candidate_rasters(session: requests.Session, county_geom_4269) -> List[Raster]:
    """Active rasters intersecting the county, with footprint coverage, native
    CRS and pixel size; sorted by coverage (descending)."""
    import geopandas as gpd
    import shapely
    from shapely.geometry import Polygon

    query_geom = county_geom_4269.simplify(0.0002)
    js = _request_json(session, "POST", f"{SERVICE_URL}/query", data={
        "where": "Category=1",
        "geometry": json.dumps(_esri_polygon(query_geom)),
        "geometryType": "esriGeometryPolygon",
        "inSR": 4269,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "OBJECTID,Name",
        "returnGeometry": "true",
        "outSR": 4269,
        "f": "json",
    })
    # coverage measured in an equal-area CRS
    county_ea = gpd.GeoSeries([county_geom_4269], crs=4269).to_crs(5070).iloc[0]
    out: List[Raster] = []
    for f in js.get("features", []):
        a = f["attributes"]
        name = str(a["Name"]).strip()
        year = _raster_year(name)
        if year is None:
            print(f"  ⚠ OSIP raster {name!r} (#{a['OBJECTID']}) has no year in its name - ignored", flush=True)
            continue
        rings = f["geometry"]["rings"]
        fp = shapely.union_all([Polygon(r).buffer(0) for r in rings])
        fp_ea = gpd.GeoSeries([fp], crs=4269).to_crs(5070).iloc[0]
        coverage = fp_ea.intersection(county_ea).area / county_ea.area
        if coverage <= 0:
            continue
        info = _request_json(session, "GET", f"{SERVICE_URL}/{a['OBJECTID']}/info", params={"f": "json"})
        epsg = int(info["extent"]["spatialReference"].get("latestWkid") or info["extent"]["spatialReference"]["wkid"])
        if epsg not in NATIVE_EPSGS:
            raise RuntimeError(f"OSIP raster {name} (#{a['OBJECTID']}) is in EPSG:{epsg}, "
                               f"expected one of {NATIVE_EPSGS}")
        out.append(Raster(int(a["OBJECTID"]), name, year, epsg, float(info["pixelSizeX"]), coverage))
    return sorted(out, key=lambda r: -r.coverage)


def select_county_raster(
    county: str, session: Optional[requests.Session] = None, county_geom=None,
    imagery_year: Optional[int] = None,
) -> Tuple[Raster, List[Raster]]:
    """(chosen raster, all candidates): the newest raster covering
    (nearly) all of the county - or, with `imagery_year`, the covering raster
    from that year."""
    session = session or make_session()
    county_geom = county_geom if county_geom is not None else _county_geometry(county)
    cands = candidate_rasters(session, county_geom)
    if not cands:
        raise RuntimeError(f"OH/{county}: no active OSIP raster intersects this county")
    best = cands[0].coverage
    covering = [r for r in cands if r.coverage >= MIN_RELATIVE_COVERAGE * best]
    if imagery_year is not None:
        covering = [r for r in covering if r.year == imagery_year]
        if not covering:
            raise ValueError(
                f"OH/{county}: no county-wide OSIP raster from {imagery_year} "
                f"(candidates: {[(r.name, round(r.coverage, 3)) for r in cands]})"
            )
    # newest; then finest native resolution; then best coverage
    chosen = max(covering, key=lambda r: (r.year, -r.native_res_ft, r.coverage))
    return chosen, cands


# ---------------- tiling ----------------

def county_tiles(raster: Raster, area_native) -> List[TileJob]:
    """5000 ft grid tiles (in the raster's native CRS) touching `area_native`."""
    import math

    import shapely

    xmin, ymin, xmax, ymax = area_native.bounds
    jobs = []
    for x in range(math.floor(xmin / TILE_FT), math.ceil(xmax / TILE_FT)):
        for y in range(math.floor(ymin / TILE_FT), math.ceil(ymax / TILE_FT)):
            box = shapely.box(x * TILE_FT, y * TILE_FT, (x + 1) * TILE_FT, (y + 1) * TILE_FT)
            if area_native.intersects(box):
                jobs.append(TileJob(raster, float(x * TILE_FT), float(y * TILE_FT)))
    return jobs


def needed_blocks(job: TileJob, mask_native, area_native) -> List[Tuple[int, int]]:
    """(row, col) blocks of `job` touching `area_native` and within
    MASK_BUFFER_FT of the mask."""
    import numpy as np
    import shapely

    if mask_native is None:
        return []
    cells = [(r, c) for r in range(BLOCKS_PER_SIDE) for c in range(BLOCKS_PER_SIDE)]
    blocks = np.array([shapely.box(*job.block_bounds(r, c)) for r, c in cells])
    b = MASK_BUFFER_FT
    buffered = np.array([shapely.box(x0 - b, y0 - b, x1 + b, y1 + b)
                         for x0, y0, x1, y1 in (job.block_bounds(r, c) for r, c in cells)])
    hits = shapely.intersects(area_native, blocks) & shapely.intersects(mask_native, buffered)
    return [cell for cell, hit in zip(cells, hits) if hit]


# ---------------- tile download ----------------

def _tile_tags(raster: Raster, county: str) -> Dict[str, str]:
    return {
        "OSIP_RASTER": raster.name,
        "OSIP_OBJECTID": str(raster.object_id),
        "OSIP_IMAGERY_YEAR": str(raster.year),
        "OSIP_NATIVE_RES_FT": f"{raster.native_res_ft:g}",
        "OSIP_COUNTY": county,
        "OSIP_BLOCK_FT": str(BLOCK_FT),
        "OSIP_MASK_BUFFER_FT": str(MASK_BUFFER_FT),
        "OSIP_COUNTY_BUFFER_FT": str(COUNTY_BUFFER_FT),
    }


def _is_complete_tile(path: Path, job: TileJob, county: str) -> bool:
    """True if `path` was fully written by this fetcher for the same raster
    and settings (files are only renamed into place after every block)."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            tags = ds.tags()
            return (
                ds.width == TILE_PX and ds.height == TILE_PX and ds.count == 3
                and ds.crs is not None and ds.crs.to_epsg() == job.raster.epsg
                and abs(ds.bounds.left - job.xmin) < 1e-6 and abs(ds.bounds.bottom - job.ymin) < 1e-6
                and bool(tags.get("VALID_WINDOWS"))
                and all(tags.get(k) == v for k, v in _tile_tags(job.raster, county).items())
            )
    except Exception:
        return False


def _export_block(session: requests.Session, job: TileJob, row: int, col: int):
    """Fetch one block as a (3, BLOCK_PX, BLOCK_PX) uint8 array."""
    import numpy as np
    from rasterio.io import MemoryFile

    bbox = job.block_bounds(row, col)
    epsg = job.raster.epsg
    params = {
        "bbox": ",".join(f"{v:.1f}" for v in bbox),
        "bboxSR": epsg,
        "imageSR": epsg,
        "size": f"{BLOCK_PX},{BLOCK_PX}",
        "format": "tiff",
        "compression": "LZ77",  # lossless
        "pixelType": "U8",
        "interpolation": "RSP_NearestNeighbor",
        "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicLockRaster",
                                  "lockRasterIds": [job.raster.object_id]}),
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


def _valid_window(job: TileJob, row: int, col: int, area_native) -> str:
    """VALID_WINDOWS entry for block (row, col): the pixel bbox of the block's
    part of `area_native`, so clipped-away margins don't claim chip cells."""
    import math

    import shapely

    x0, y0, x1, y1 = job.block_bounds(row, col)
    part = shapely.intersection(area_native, shapely.box(x0, y0, x1, y1))
    c0, r0 = col * BLOCK_PX, row * BLOCK_PX
    if part.is_empty:
        return f"{c0},{r0},{BLOCK_PX},{BLOCK_PX}"
    px0, py0, px1, py1 = part.bounds
    left = max(0, math.floor((px0 - x0) / RES_FT))
    right = min(BLOCK_PX, math.ceil((px1 - x0) / RES_FT))
    top = max(0, math.floor((y1 - py1) / RES_FT))
    bottom = min(BLOCK_PX, math.ceil((y1 - py0) / RES_FT))
    return f"{c0 + left},{r0 + top},{max(1, right - left)},{max(1, bottom - top)}"


def _clip_to_area(arr, job: TileJob, row: int, col: int, area_native) -> None:
    """Zero (NoData) pixels of block (row, col) outside `area_native`, in place.
    `area_native` must not be shared across threads: GEOS builds prepared
    geometry indexes lazily, and concurrent use segfaults."""
    import shapely
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    x0, y0, x1, y1 = job.block_bounds(row, col)
    box = shapely.box(x0, y0, x1, y1)
    if area_native.contains(box):
        return
    outside = geometry_mask([area_native.intersection(box)], out_shape=arr.shape[1:],
                            transform=from_origin(x0, y1, RES_FT, RES_FT))
    arr[:, outside] = 0


def download_tile(
    session: requests.Session, job: TileJob, blocks: List[Tuple[int, int]], dest_dir: Path,
    county: str, area_native,
) -> str:
    """Fetch `blocks` of one tile into a sparse GeoTIFF dest_dir/job.filename.
    `area_native` is this tile's own (unprepared) part of the buffered county.
    Returns downloaded|skipped|failed."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    dest = dest_dir / job.filename
    if dest.exists():
        if _is_complete_tile(dest, job, county):
            return "skipped"
        dest.unlink()

    profile = {
        "driver": "GTiff",
        "width": TILE_PX,
        "height": TILE_PX,
        "count": 3,
        "dtype": "uint8",
        "nodata": 0,
        "crs": CRS.from_epsg(job.raster.epsg),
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
            out.update_tags(**_tile_tags(job.raster, county), VALID_WINDOWS=";".join(
                _valid_window(job, r, c, area_native) for r, c in blocks))
            for r, c in blocks:
                arr = _export_block(session, job, r, c)
                _clip_to_area(arr, job, r, c, area_native)
                out.write(arr, window=Window(c * BLOCK_PX, r * BLOCK_PX, BLOCK_PX, BLOCK_PX))
        os.replace(tmp, dest)
        return "downloaded"
    except Exception as e:
        print(f"  ✗ {job.filename} ({job.raster.name} #{job.raster.object_id}): {e}", flush=True)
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
    """Download an Ohio county's RGB imagery at 0.5 ft near the NHD mask into
    `dest_dir` (one sparse GeoTIFF per 5000 ft grid tile in the chosen
    raster's native CRS).

    Uses the newest OSIP raster covering the whole county unless
    `imagery_year` pins one. Returns download stats ('year', 'failed', ...),
    matching indiana_cogs.download_6in_tiles.
    """
    import geopandas as gpd
    import shapely

    s = make_session()
    dest_dir = Path(dest_dir)
    ensure_dir(dest_dir)

    county_geom = _county_geometry(county)
    raster, cands = select_county_raster(county, s, county_geom, imagery_year)
    others = ", ".join(f"{r.name} {100 * r.coverage:.1f}%" for r in cands if r != raster)
    print(f"OH/{county}: using OSIP raster {raster.name} (#{raster.object_id}, {raster.year}, "
          f"native {raster.native_res_ft:g} ft, EPSG:{raster.epsg}, covers {100 * raster.coverage:.1f}% "
          f"of the county polygon); other candidates: {others or 'none'}", flush=True)

    area_native = (gpd.GeoSeries([county_geom], crs=4269).to_crs(raster.epsg)
                   .iloc[0].buffer(COUNTY_BUFFER_FT))
    shapely.prepare(area_native)

    tiles = county_tiles(raster, area_native)
    mask = _mask_near(area_native, raster.epsg)
    jobs = [(t, b) for t in tiles if (b := needed_blocks(t, mask, area_native))]
    n_blocks = sum(len(b) for _, b in jobs)
    print(f"OH/{county}: {len(tiles)} grid tiles; {len(jobs)} near the NHD mask, "
          f"{n_blocks}/{len(tiles) * BLOCKS_PER_SIDE ** 2} blocks to fetch", flush=True)

    # Drop this fetcher's tiles that aren't part of the current job set (e.g.
    # left over from a different raster) so they don't leak into the mosaic.
    wanted = {j.filename for j, _ in jobs}
    for stale in dest_dir.glob("oh_*.tif"):
        if stale.name not in wanted:
            print(f"  removing stale raw tile {stale.name}", flush=True)
            stale.unlink()

    workers = max(1, min(max_workers, _concurrency_cap()))
    downloaded = skipped = failed = 0
    failed_files: List[Tuple[str, str]] = []
    desc = f"{safe_name(county.strip())} {raster.name}"
    t0 = time.time()

    with tqdm(total=len(jobs), unit="tile", desc=desc) as pbar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # per-tile clip areas, built here so worker threads never share a geometry
            futures = {
                pool.submit(download_tile, s, job, blocks, dest_dir, county,
                            shapely.intersection(area_native, shapely.box(
                                job.xmin, job.ymin, job.xmin + TILE_FT, job.ymin + TILE_FT))): (job, blocks)
                for job, blocks in jobs
            }
            fetched_blocks = 0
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
                    failed_files.append((job.filename, f"{job.raster.name} OBJECTID={job.raster.object_id}"))
                pbar.update(1)
                dt = max(time.time() - t0, 1e-6)
                pbar.set_postfix({"dl": downloaded, "skip": skipped, "fail": failed,
                                  "Mpx/s": f"{fetched_blocks * BLOCK_PX ** 2 / dt / 1e6:.1f}"})

    elapsed = time.time() - t0
    if fetched_blocks:
        print(f"OH/{county}: fetched {fetched_blocks} blocks in {elapsed / 60:.1f} min "
              f"({fetched_blocks * BLOCK_PX ** 2 / elapsed / 1e6:.1f} Mpx/s at {workers} concurrent)", flush=True)
    if failed_files:
        print(f"\n⚠ WARNING: {len(failed_files)}/{len(jobs)} raw tile download(s) FAILED for "
              f"OH/{county} - re-run to retry (completed tiles are skipped):")
        for name, src in failed_files:
            print(f"    - {name}  <-  {src}")

    return {
        "county": county,
        "year": raster.year,
        "year_source": "specified" if imagery_year is not None else "newest county-wide raster",
        "raster": raster.name,
        "native_res_ft": raster.native_res_ft,
        "output_dir": str(dest_dir),
        "native_epsgs": [raster.epsg],
        "source_tiles": len(tiles),
        "blocks": n_blocks,
        "total": len(jobs),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "failed_files": failed_files,
        "elapsed_s": elapsed,
    }
