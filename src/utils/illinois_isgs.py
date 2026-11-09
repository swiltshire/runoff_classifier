# illinois_isgs.py
"""Illinois raw imagery source: ISGS "Illinois 911 Aerial Acquisition" (2025),
6-inch orthoimagery. Used only for state "IL" (dispatched via
utils.imagery_sources).

https://clearinghouse.isgs.illinois.edu/data/imagery/illinois-911-aerial-acquisition/

Source layout: the imagery is only published as 8 ArcGIS ImageServers (4 blocks
x East/West State Plane zone); there is no bulk file download, and the
services' `download` operation errors server-side. Each catalog item is a
5000 x 5000 ft tile (10000 x 10000 px) on the IL State Plane tile grid,
natively in EPSG:3435 (East services) or EPSG:3436 (West services). A tile's
position comes from its footprint, snapped to the 5000 ft grid. The item
`Name` is NOT parsed: it is "{xmin/1000}{ymin/1000:04d}" without zero
padding of x (e.g. "9451355" -> x 945000), so its length varies.

What we fetch (the server tops out around 20 Mpx/s in aggregate, so we fetch as
little as possible):
- RGB only (inference never reads NIR), lossless (Indiana's training imagery
  was lossless; JPEG would add a domain shift).
- Mask-aware: inference only scores 512 px (256 ft) windows that touch the NHD
  mask, so only BLOCK_FT blocks within MASK_BUFFER_FT of the mask are fetched
  (~36% of the state's area). Each tile is written as one sparse GeoTIFF (block
  grid == internal tiling, nodata 0); unfetched blocks read as NoData and take
  no disk space. Filled blocks are listed in the VALID_WINDOWS tag, so the chip
  pipeline only generates chips where there is data. Tiles with no such block
  are not written at all. If a later
  analysis needs imagery farther from waterways, increase MASK_BUFFER_FT: tiles
  written with a different buffer are re-fetched.
- Each block is an `exportImage` at native CRS/resolution locked to that single
  raster (no server-side mosaicking or resampling).

East and West services overlap along the zone boundary. A county takes all
tiles from the zone covering most of it, plus other-zone tiles only where the
primary zone leaves a gap, so overlap ground isn't fetched twice.

Chicago-area counties were not flown (Cook, DuPage, Lake ~0%; McHenry, Will,
Kane <5%; Kendall ~20%) - those yield few or zero tiles, with a warning.
"""

from __future__ import annotations

import functools
import io
import json
import os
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

SERVICE_BASE = "https://data.isgs.illinois.edu/arcgis/rest/services/Imagery"
IMAGERY_YEAR = 2025
STATE = "IL"

# (service name, native EPSG code)
SERVICES: Tuple[Tuple[str, int], ...] = tuple(
    (f"IL_Blk{block}_{zone}_{IMAGERY_YEAR}", epsg)
    for block in (1, 2, 3, 4)
    for zone, epsg in (("East", 3435), ("West", 3436))
)

TILE_FT = 5000
RES_FT = 0.5
TILE_PX = int(TILE_FT / RES_FT)            # 10000
BLOCK_FT = 1000                            # fetch unit; 5 x 5 per tile
BLOCK_PX = int(BLOCK_FT / RES_FT)          # 2000 (< service max 4100)
BLOCKS_PER_SIDE = TILE_FT // BLOCK_FT
INTERNAL_TILE_PX = 400                     # divides BLOCK_PX, multiple of 16
MASK_BUFFER_FT = 300                       # > one 256 ft inference window
BAND_IDS = (0, 1, 2)                       # R, G, B

# The ISGS server is a shared university host; total concurrent requests are
# capped here regardless of the pipeline-wide max_workers.
MAX_CONCURRENT_REQUESTS = 24

QUERY_PAGE = 500
REQUEST_TIMEOUT = (15, 300)
# Rides out a ~4 min ISGS outage before a block counts as failed (a county
# aborts once >20 tiles fail; re-running resumes).
ATTEMPTS = 6


def _backoff(attempt: int) -> None:
    time.sleep(min(60, 15 * (attempt + 1)))


@dataclass(frozen=True)
class TileJob:
    service: str
    epsg: int
    object_id: int
    name: str
    xmin: float  # native feet, on the 5000 ft grid
    ymin: float

    @property
    def origin(self) -> Tuple[float, float]:
        return self.xmin, self.ymin

    @property
    def filename(self) -> str:
        return f"il{IMAGERY_YEAR}_{self.epsg}_{int(self.xmin) // 1000:04d}{int(self.ymin) // 1000:04d}.tif"

    def block_bounds(self, row: int, col: int) -> Tuple[float, float, float, float]:
        """Native-CRS bounds of block (row, col); row 0 is the top (north) row."""
        xmin, ymin = self.origin
        x0 = xmin + col * BLOCK_FT
        y1 = ymin + TILE_FT - row * BLOCK_FT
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
            print(f"  ↻ ISGS retry {attempt + 1}/{ATTEMPTS} ({type(e).__name__}: {str(e)[:200]})", flush=True)
            _backoff(attempt)
    raise RuntimeError(f"ISGS request failed after {ATTEMPTS} attempts: {last}")


# ---------------- county / mask geometry ----------------

def _county_geometry(county: str):
    """County polygon (EPSG:4269), ~50 m buffered and simplified for querying."""
    import geopandas as gpd

    from utils.county_boundaries import get_county_boundary_path

    cfg = states.get_state(STATE)
    gdf = gpd.read_file(get_county_boundary_path(county, state_fips=cfg.fips)).to_crs(4269)
    geom = gdf.geometry.union_all()
    return geom.buffer(0.0005).simplify(0.0002)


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
        raise FileNotFoundError(f"IL NHD mask not found at {path} (or in S3)")
    return path


@functools.lru_cache(maxsize=1)
def _nhd_mask():
    """(GeoDataFrame of the IL NHD mask polygons, its CRS)."""
    import geopandas as gpd

    gdf = gpd.read_file(_ensure_nhd_mask_local())
    return gdf, gdf.crs


def _mask_near(county_geom_4269, epsg: int):
    """NHD mask clipped to around the county, in `epsg`, prepared; None if empty."""
    import geopandas as gpd
    import shapely

    gdf, crs = _nhd_mask()
    # two tile widths, in the mask CRS's units: covers tiles straddling the county edge
    margin = 2 * TILE_FT * 0.3048006 / crs.axis_info[0].unit_conversion_factor
    xmin, ymin, xmax, ymax = gpd.GeoSeries([county_geom_4269], crs=4269).to_crs(crs).total_bounds
    parts = [shapely.clip_by_rect(g, xmin - margin, ymin - margin, xmax + margin, ymax + margin)
             for g in gdf.geometry.values]
    parts = [p for p in parts if not p.is_empty]
    if not parts:
        return None
    clipped = gpd.GeoSeries(parts, crs=crs).to_crs(epsg).union_all()
    shapely.prepare(clipped)
    return clipped


def needed_blocks(job: TileJob, mask_native) -> List[Tuple[int, int]]:
    """(row, col) blocks of `job` within MASK_BUFFER_FT of the mask."""
    import numpy as np
    import shapely

    if mask_native is None:
        return []
    cells = [(r, c) for r in range(BLOCKS_PER_SIDE) for c in range(BLOCKS_PER_SIDE)]
    boxes = []
    for r, c in cells:
        x0, y0, x1, y1 = job.block_bounds(r, c)
        b = MASK_BUFFER_FT
        boxes.append(shapely.box(x0 - b, y0 - b, x1 + b, y1 + b))
    hits = shapely.intersects(mask_native, np.array(boxes))
    return [cell for cell, hit in zip(cells, hits) if hit]


# ---------------- catalog queries ----------------

def _esri_polygon(geom) -> Dict:
    from shapely.geometry import mapping

    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    rings = []
    for p in polys:
        rings.append([list(c) for c in mapping(p.exterior)["coordinates"]])
        rings.extend([list(c) for c in mapping(i)["coordinates"]] for i in p.interiors)
    return {"rings": rings, "spatialReference": {"wkid": 4269}}


def _query_tiles(session: requests.Session, service: str, epsg: int, geom) -> List[Tuple[TileJob, object]]:
    """All primary catalog items of `service` intersecting `geom`, with
    their footprints (EPSG:4269). Footprints are requested in the native CRS
    to locate each tile on the 5000 ft grid, then reprojected locally."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    url = f"{SERVICE_BASE}/{service}/ImageServer/query"
    data = {
        "where": "Category=1",
        "geometry": json.dumps(_esri_polygon(geom)),
        "geometryType": "esriGeometryPolygon",
        "inSR": 4269,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "OBJECTID,Name",
        "returnGeometry": "true",
        "outSR": epsg,
        "geometryPrecision": 2,
        "resultRecordCount": QUERY_PAGE,
        "f": "json",
    }
    jobs: List[TileJob] = []
    footprints = []
    offset = 0
    while True:
        js = _request_json(session, "POST", url, data={**data, "resultOffset": offset})
        feats = js.get("features", [])
        for f in feats:
            a = f["attributes"]
            fp = Polygon(f["geometry"]["rings"][0]).buffer(0)
            minx, miny, maxx, maxy = fp.bounds
            # footprints are stored in Web Mercator server-side, so they come
            # back a few feet off the grid; snap the centroid instead
            c = fp.centroid
            xmin = (c.x // TILE_FT) * TILE_FT
            ymin = (c.y // TILE_FT) * TILE_FT
            if (abs(maxx - minx - TILE_FT) > 50 or abs(maxy - miny - TILE_FT) > 50
                    or abs(minx - xmin) > 50 or abs(miny - ymin) > 50):
                # not a clean grid square (e.g. clipped footprint): ask for the
                # raster's own extent, which is authoritative
                info = _request_json(session, "GET", f"{SERVICE_BASE}/{service}/ImageServer/{a['OBJECTID']}/info",
                                     params={"f": "json"})
                ext = info["extent"]
                xmin, ymin = float(ext["xmin"]), float(ext["ymin"])
                if (xmin % TILE_FT or ymin % TILE_FT or ext["xmax"] - xmin != TILE_FT
                        or ext["ymax"] - ymin != TILE_FT or info.get("pixelSizeX") != RES_FT):
                    raise RuntimeError(
                        f"{service} #{a['OBJECTID']} ({a['Name']}): extent {ext} is not a "
                        f"{TILE_FT} ft grid tile at {RES_FT} ft - the ISGS tile layout assumption no longer holds"
                    )
            jobs.append(TileJob(service, epsg, int(a["OBJECTID"]), str(a["Name"]).strip(), xmin, ymin))
            footprints.append(fp)
        offset += len(feats)
        if not feats or not js.get("exceededTransferLimit"):
            break
    if not jobs:
        return []
    fps_4269 = gpd.GeoSeries(footprints, crs=epsg).to_crs(4269).values
    return list(zip(jobs, fps_4269))


def select_county_tiles(
    county: str, session: Optional[requests.Session] = None, county_geom=None
) -> List[TileJob]:
    """Tiles covering `county`: every tile of the zone (EPSG) covering most
    of the county, plus other-zone tiles only where that leaves gaps."""
    from shapely.ops import unary_union

    session = session or make_session()
    county_geom = county_geom if county_geom is not None else _county_geometry(county)

    by_epsg: Dict[int, Dict[Tuple[float, float], Tuple[TileJob, object]]] = {}
    for service, epsg in SERVICES:
        for job, fp in _query_tiles(session, service, epsg, county_geom):
            # same grid tile in two blocks of one zone -> keep one
            by_epsg.setdefault(epsg, {}).setdefault(job.origin, (job, fp))

    if not by_epsg:
        return []

    cover = {
        epsg: unary_union([fp for _, fp in tiles.values()]).intersection(county_geom)
        for epsg, tiles in by_epsg.items()
    }
    primary = max(cover, key=lambda e: cover[e].area)
    selected = [job for job, _ in by_epsg[primary].values()]

    # ~10 m negative buffer drops slivers from the ~2 ft footprint
    # reprojection noise between zones
    gap = county_geom.difference(unary_union([fp for _, fp in by_epsg[primary].values()])).buffer(-0.0001)
    if not gap.is_empty:
        for epsg, tiles in by_epsg.items():
            if epsg == primary:
                continue
            selected.extend(job for job, fp in tiles.values() if fp.intersects(gap))
    return sorted(selected, key=lambda j: (j.epsg, j.origin))


# ---------------- tile download ----------------

def _tile_tags() -> Dict[str, str]:
    return {
        "ISGS_IMAGERY_YEAR": str(IMAGERY_YEAR),
        "ISGS_BLOCK_FT": str(BLOCK_FT),
        "ISGS_MASK_BUFFER_FT": str(MASK_BUFFER_FT),
        "ISGS_BANDS": ",".join(map(str, BAND_IDS)),
    }


def _is_complete_tile(path: Path, epsg: int) -> bool:
    """True if `path` was fully written by this fetcher with the current
    block/buffer/band settings (files are only ever renamed into place
    after every block is written)."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            tags = ds.tags()
            return (
                ds.width == TILE_PX and ds.height == TILE_PX and ds.count == len(BAND_IDS)
                and ds.crs is not None and ds.crs.to_epsg() == epsg
                and bool(tags.get("VALID_WINDOWS"))
                and all(tags.get(k) == v for k, v in _tile_tags().items())
            )
    except Exception:
        return False


def _export_block(session: requests.Session, job: TileJob, row: int, col: int):
    """Fetch one block as a (len(BAND_IDS), BLOCK_PX, BLOCK_PX) uint8 array."""
    import numpy as np
    from rasterio.io import MemoryFile

    bbox = job.block_bounds(row, col)
    url = f"{SERVICE_BASE}/{job.service}/ImageServer/exportImage"
    params = {
        "bbox": ",".join(f"{v:.1f}" for v in bbox),
        "bboxSR": job.epsg,
        "imageSR": job.epsg,
        "size": f"{BLOCK_PX},{BLOCK_PX}",
        "bandIds": ",".join(map(str, BAND_IDS)),
        "format": "tiff",
        "compression": "LZ77",  # lossless
        "pixelType": "U8",
        "interpolation": "RSP_NearestNeighbor",
        "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicLockRaster", "lockRasterIds": [job.object_id]}),
        "f": "json",
    }
    shape = (len(BAND_IDS), BLOCK_PX, BLOCK_PX)

    last: Optional[Exception] = None
    for attempt in range(ATTEMPTS):
        try:
            js = _request_json(session, "GET", url, params=params)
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
            # Nodata 0 is per band in GDAL: lift zero channels of real pixels
            # to 1 so e.g. (3, 2, 0) doesn't render blue as NoData. All-zero
            # pixels are outside the raster and stay NoData.
            arr[(arr == 0) & arr.any(axis=0)] = 1
            return arr
        except (requests.RequestException, ValueError, RuntimeError, OSError) as e:
            last = e
            print(f"  ↻ {job.filename} block r{row}c{col} retry {attempt + 1}/{ATTEMPTS} "
                  f"({type(e).__name__}: {str(e)[:200]})", flush=True)
            _backoff(attempt)
    raise RuntimeError(f"{job.filename} block r{row}c{col}: {last}")


def download_tile(
    session: requests.Session, job: TileJob, blocks: List[Tuple[int, int]], dest_dir: Path
) -> str:
    """Fetch `blocks` of one tile into a sparse GeoTIFF dest_dir/job.filename.
    Returns downloaded|skipped|failed."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    dest = dest_dir / job.filename
    if dest.exists():
        if _is_complete_tile(dest, job.epsg):
            return "skipped"
        dest.unlink()

    xmin, ymin = job.origin
    profile = {
        "driver": "GTiff",
        "width": TILE_PX,
        "height": TILE_PX,
        "count": len(BAND_IDS),
        "dtype": "uint8",
        "nodata": 0,
        "crs": CRS.from_epsg(job.epsg),
        "transform": from_origin(xmin, ymin + TILE_FT, RES_FT, RES_FT),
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
            out.update_tags(**_tile_tags(), ISGS_SERVICE=job.service, ISGS_OBJECTID=str(job.object_id),
                            VALID_WINDOWS=";".join(
                                f"{c * BLOCK_PX},{r * BLOCK_PX},{BLOCK_PX},{BLOCK_PX}" for r, c in blocks))
            for r, c in blocks:
                arr = _export_block(session, job, r, c)
                out.write(arr, window=Window(c * BLOCK_PX, r * BLOCK_PX, BLOCK_PX, BLOCK_PX))
        os.replace(tmp, dest)
        return "downloaded"
    except Exception as e:
        print(f"  ✗ {job.filename} ({job.service} #{job.object_id}): {e}", flush=True)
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
    """Download an Illinois county's 6-inch RGB imagery near the NHD mask into
    `dest_dir` (one sparse GeoTIFF per 5000 ft source tile).

    Only the 2025 acquisition exists; `imagery_year` must be None or 2025.
    Returns download stats ('year', 'failed', ...), matching
    indiana_cogs.download_6in_tiles.
    """
    if imagery_year not in (None, IMAGERY_YEAR):
        raise ValueError(f"IL imagery is only available for {IMAGERY_YEAR} (requested {imagery_year})")

    s = make_session()
    dest_dir = Path(dest_dir)
    ensure_dir(dest_dir)

    county_geom = _county_geometry(county)
    tiles = select_county_tiles(county, s, county_geom)
    zones = sorted({j.epsg for j in tiles})
    if not tiles:
        print(f"⚠ WARNING: IL/{county}: no ISGS {IMAGERY_YEAR} imagery intersects this county "
              f"(Chicago-area counties were not flown) - nothing downloaded.", flush=True)

    masks = {epsg: _mask_near(county_geom, epsg) for epsg in zones}
    jobs = [(t, b) for t in tiles if (b := needed_blocks(t, masks[t.epsg]))]
    n_blocks = sum(len(b) for _, b in jobs)
    print(f"IL/{county}: {len(tiles)} source tiles (EPSG {zones}); {len(jobs)} near the NHD mask, "
          f"{n_blocks}/{len(tiles) * BLOCKS_PER_SIDE ** 2} blocks to fetch", flush=True)

    workers = max(1, min(max_workers, MAX_CONCURRENT_REQUESTS))
    downloaded = skipped = failed = 0
    failed_files: List[Tuple[str, str]] = []
    desc = f"{safe_name(county.strip())} 06in tiles ({IMAGERY_YEAR})"

    with tqdm(total=len(jobs), unit="tile", desc=desc) as pbar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(download_tile, s, job, blocks, dest_dir): job for job, blocks in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    res = fut.result()
                except Exception:
                    res = "failed"
                if res == "downloaded":
                    downloaded += 1
                elif res == "skipped":
                    skipped += 1
                else:
                    failed += 1
                    failed_files.append((job.filename, f"{job.service} OBJECTID={job.object_id}"))
                pbar.update(1)
                pbar.set_postfix({"dl": downloaded, "skip": skipped, "fail": failed})

    if failed_files:
        print(f"\n⚠ WARNING: {len(failed_files)}/{len(jobs)} raw tile download(s) FAILED for "
              f"IL/{county} - re-run to retry (completed tiles are skipped):")
        for name, src in failed_files:
            print(f"    - {name}  <-  {src}")

    return {
        "county": county,
        "year": IMAGERY_YEAR,
        "year_source": "specified" if imagery_year is not None else "only available",
        "output_dir": str(dest_dir),
        "native_epsgs": zones,
        "source_tiles": len(tiles),
        "blocks": n_blocks,
        "total": len(jobs),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "failed_files": failed_files,
    }
