# iowa_eagleview.py
"""Iowa raw imagery source: EagleView (Pictometry CONNECT) orthomosaics served
over WMTS. Used only for state "IA" (dispatched via utils.imagery_sources).

Status: EVALUATION. EagleView sent a trial endpoint covering Cedar County only
(2008/2016/2019/2023/2026 layers); statewide imagery has not been purchased.

Endpoint: the WMTS URL embeds an account key, so it is NOT in the repo. It is
read from the EAGLEVIEW_WMTS_URL env var, else from the git-ignored file
data/IA/eagleview_wmts_url.txt, e.g.
    https://svc.pictometry.com/Image/<ACCOUNT-KEY>/wmts

Source layout (verified 2026-11-06 against the Cedar trial endpoint):
- One WMTS layer per county x acquisition, titled e.g.
  "IACEDA26-MOSAICS (IACEDA003) (2026 EagleView Mosaic)". Layers whose title
  isn't "(YYYY EagleView Mosaic)" (e.g. the 2008 "Custom Mosaic", which is
  non-Pictometry imagery with a bogus extent) are ignored.
- Only TileMatrixSet GoogleMapsCompatible (EPSG:3857), 256 px RGB PNG tiles
  (no alpha). There is no native State Plane product, so raw tiles are written
  in EPSG:3857 and the chip pipeline warps them to the canonical CRS.
- z20 is ~0.37 ft ground resolution at Iowa latitudes (0.73 ft at z19, too
  coarse). The 2026 layer goes to z21, but z21 is visibly upsampled from z20,
  so z20 is fetched and the chip warp resamples it to 0.5 ft.
- No imagery: 404 outside the layer's extent, but HTTP 500 with an EMPTY body
  (from CloudFront) inside the extent where nothing was flown. Both are
  deterministic and fast, so they are treated as "no imagery" (after
  EMPTY_CONFIRMATIONS identical answers) instead of being retried like real
  errors. This is also why utils.common.make_session() isn't used: it retries
  500s 8x with backoff, which stalls on every empty tile.
- urllib's default User-Agent gets 403; requests' works, but an explicit UA is
  sent anyway.
- TileMatrixSetLimits have MinTileRow/MaxTileRow and MinTileCol/MaxTileCol
  transposed; parse_capabilities() checks them against the layer's WGS84 bbox.
- Throughput scaled ~linearly with concurrency up to at least 64 requests
  (~250 tiles/s, ~22 MB/s), no throttling observed.

What we fetch:
- Every z20 tile of each BLOCK_TILES x BLOCK_TILES block that intersects the
  county (buffered COUNTY_BUFFER_M) and, if the IA NHD mask exists, lies
  within MASK_BUFFER_FT of it (same idea as IL). Without a mask the whole
  county is fetched, with a warning.
- Raw tiles are RAW_TILES x RAW_TILES z20 tiles (8192 px) on the global WMTS
  grid, written as sparse GeoTIFFs (internal tiling == WMTS tiles, nodata 0;
  unfetched or empty WMTS tiles take no disk space). Blocks that got imagery
  are listed in VALID_WINDOWS so the chip pipeline only claims chips there.
- Pixel value 0 in all bands is NoData downstream. GDAL applies nodata 0 per
  band, so every real 0 channel value is lifted to 1 (otherwise a dark pixel
  like (28, 12, 0) renders with blue as NoData).
- When several layers of the chosen year intersect a county (e.g. after a
  statewide purchase, neighboring counties' layers), each tile is taken from
  the layer covering most of the county, falling back to the others only
  where that one has no imagery.
"""

from __future__ import annotations

import functools
import io
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from utils import states
from utils.common import ensure_dir, safe_name

STATE = "IA"
URL_ENV = "EAGLEVIEW_WMTS_URL"
URL_FILE_NAME = "eagleview_wmts_url.txt"
CONCURRENCY_ENV = "EAGLEVIEW_CONCURRENCY"

TILE_MATRIX_SET = "GoogleMapsCompatible"
NATIVE_EPSG = 3857
ZOOM = 20
TILE_PX = 256
BLOCK_TILES = 8                            # fetch / VALID_WINDOWS unit (2048 px, ~750 ft)
RAW_TILES = 32                             # raw GeoTIFF = 32 x 32 WMTS tiles
BLOCK_PX = BLOCK_TILES * TILE_PX           # 2048
RAW_PX = RAW_TILES * TILE_PX               # 8192
BLOCKS_PER_SIDE = RAW_TILES // BLOCK_TILES  # 4
COUNTY_BUFFER_M = 100
MASK_BUFFER_FT = 300                       # > one 256 ft inference window

# Total concurrent tile requests (the pipeline-wide max_workers is sized for
# CPU work, so it isn't used here). 48 ~= 190 tiles/s.
DEFAULT_CONCURRENCY = 48
RAW_TILES_IN_FLIGHT = 4
REQUEST_TIMEOUT = (15, 60)
ATTEMPTS = 6
EMPTY_CONFIRMATIONS = 2
USER_AGENT = "Mozilla/5.0 (compatible; runoff-classifier)"

WEB_MERC_HALF = 20037508.342789244
TILE_M = 2 * WEB_MERC_HALF / 2 ** ZOOM     # tile width in EPSG:3857 metres
RES_M = TILE_M / TILE_PX

_NS = {
    "wmts": "http://www.opengis.net/wmts/1.0",
    "ows": "http://www.opengis.net/ows/1.1",
}
_YEAR_RE = re.compile(r"\((\d{4}) EagleView Mosaic\)")


def _backoff(attempt: int) -> None:
    time.sleep(min(30, 2 * 2 ** attempt))


# ---------------- endpoint / session ----------------

def endpoint_file() -> Path:
    return states.state_data_dir(STATE) / URL_FILE_NAME


def wmts_base_url() -> str:
    url = os.environ.get(URL_ENV, "").strip()
    if not url and endpoint_file().exists():
        url = endpoint_file().read_text().strip()
    if not url:
        raise RuntimeError(
            f"EagleView WMTS endpoint not configured: set ${URL_ENV} or write the URL "
            f"(https://svc.pictometry.com/Image/<ACCOUNT-KEY>/wmts) to {endpoint_file()}"
        )
    return url.split("?")[0].rstrip("/")


def _concurrency() -> int:
    return max(1, int(os.environ.get(CONCURRENCY_ENV, DEFAULT_CONCURRENCY)))


def make_wmts_session(pool_size: int) -> requests.Session:
    """Session with NO automatic status retries (see module docstring)."""
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=pool_size, max_retries=0)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": USER_AGENT})
    return s


# ---------------- capabilities ----------------

@dataclass(frozen=True)
class Layer:
    identifier: str
    title: str
    year: int
    abstract: str
    bbox_wgs84: Tuple[float, float, float, float]
    template: str
    # zoom -> (min_row, max_row, min_col, max_col)
    limits: Dict[int, Tuple[int, int, int, int]] = field(hash=False, compare=False)

    def tile_url(self, col: int, row: int, zoom: int = ZOOM) -> str:
        return (self.template.replace("{Style}", "default")
                .replace("{TileMatrixSet}", TILE_MATRIX_SET)
                .replace("{TileMatrix}", str(zoom))
                .replace("{TileCol}", str(col))
                .replace("{TileRow}", str(row)))

    def may_have(self, col: int, row: int, zoom: int = ZOOM) -> bool:
        lim = self.limits.get(zoom)
        if lim is None:
            return False
        r0, r1, c0, c1 = lim
        return r0 <= row <= r1 and c0 <= col <= c1


def _text(el, path: str) -> str:
    found = el.find(path, _NS)
    return (found.text or "").strip() if found is not None else ""


def _bbox_tile_range(bbox_wgs84: Tuple[float, float, float, float], zoom: int) -> Tuple[int, int, int, int]:
    """(min_row, max_row, min_col, max_col) of the tiles covering a WGS84 bbox."""
    n = 2 ** zoom

    def col(lon):
        return int((lon + 180) / 360 * n)

    def row(lat):
        return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)

    return row(bbox_wgs84[3]), row(bbox_wgs84[1]), col(bbox_wgs84[0]), col(bbox_wgs84[2])


def _overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def parse_capabilities(xml_text: str) -> Tuple[List[Layer], List[str]]:
    """(usable EagleView mosaic layers, titles of skipped layers)."""
    root = ET.fromstring(xml_text)
    layers, skipped = [], []
    for el in root.iterfind("wmts:Contents/wmts:Layer", _NS):
        title = _text(el, "ows:Title")
        m = _YEAR_RE.search(title)
        link = el.find("wmts:TileMatrixSetLink", _NS)
        res = el.find("wmts:ResourceURL", _NS)
        if not m or link is None or res is None or _text(link, "wmts:TileMatrixSet") != TILE_MATRIX_SET:
            skipped.append(title)
            continue
        lo = [float(v) for v in _text(el, "ows:WGS84BoundingBox/ows:LowerCorner").split()]
        hi = [float(v) for v in _text(el, "ows:WGS84BoundingBox/ows:UpperCorner").split()]
        bbox = (lo[0], lo[1], hi[0], hi[1])
        limits = {}
        for lim in link.iterfind("wmts:TileMatrixSetLimits", _NS):
            z = _text(lim, "wmts:TileMatrix")
            if not z:
                continue
            r0, r1, c0, c1 = (int(_text(lim, f"wmts:{k}")) for k in
                              ("MinTileRow", "MaxTileRow", "MinTileCol", "MaxTileCol"))
            # EagleView publishes these with rows and columns transposed
            # (verified 2026-11-06); trust whichever reading matches the bbox.
            expected = _bbox_tile_range(bbox, int(z))
            if not _overlap((r0, r1, c0, c1), expected) and _overlap((c0, c1, r0, r1), expected):
                r0, r1, c0, c1 = c0, c1, r0, r1
            limits[int(z)] = (r0, r1, c0, c1)
        layers.append(Layer(
            identifier=_text(el, "ows:Identifier"), title=title, year=int(m.group(1)),
            abstract=_text(el, "ows:Abstract"), bbox_wgs84=bbox,
            template=res.get("template"), limits=limits,
        ))
    return layers, skipped


def list_layers(session: Optional[requests.Session] = None) -> List[Layer]:
    session = session or make_wmts_session(2)
    url = f"{wmts_base_url()}?SERVICE=WMTS&REQUEST=GetCapabilities&VERSION=1.0.0"
    last: Optional[Exception] = None
    for attempt in range(ATTEMPTS):
        try:
            r = session.get(url, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            return parse_capabilities(r.text)[0]
        except (requests.RequestException, ET.ParseError) as e:
            last = e
            _backoff(attempt)
    raise RuntimeError(f"EagleView GetCapabilities failed after {ATTEMPTS} attempts: {last}")


def select_layers(
    layers: Sequence[Layer], county_geom_4326, imagery_year: Optional[int]
) -> Tuple[int, List[Layer]]:
    """(year, layers of that year intersecting the county, by overlap desc).
    Year = `imagery_year` if given, else the newest year with ZOOM tiles."""
    from shapely.geometry import box

    hits = []
    for lyr in layers:
        if ZOOM not in lyr.limits:
            continue
        overlap = box(*lyr.bbox_wgs84).intersection(county_geom_4326).area
        if overlap > 0:
            hits.append((lyr, overlap))
    years = sorted({lyr.year for lyr, _ in hits})
    if not years:
        raise RuntimeError("no EagleView layer at z%d intersects this county" % ZOOM)
    if imagery_year is not None and imagery_year not in years:
        raise ValueError(f"no {imagery_year} EagleView imagery for this county (available: {years})")
    year = imagery_year if imagery_year is not None else years[-1]
    chosen = sorted((h for h in hits if h[0].year == year), key=lambda h: -h[1])
    return year, [lyr for lyr, _ in chosen]


# ---------------- geometry ----------------

def tile_bounds(col: int, row: int) -> Tuple[float, float, float, float]:
    """EPSG:3857 (left, bottom, right, top) of z ZOOM tile (col, row)."""
    left = -WEB_MERC_HALF + col * TILE_M
    top = WEB_MERC_HALF - row * TILE_M
    return left, top - TILE_M, left + TILE_M, top


def _county_geometry_4326(county: str):
    import geopandas as gpd

    from utils.county_boundaries import get_county_boundary_path

    cfg = states.get_state(STATE)
    return gpd.read_file(get_county_boundary_path(county, state_fips=cfg.fips)).to_crs(4326).geometry.union_all()


def _ensure_nhd_mask_local() -> Optional[Path]:
    """Local IA NHD mask path, syncing it from S3 if needed; None if it doesn't exist yet."""
    path = states.nhd_mask_path(STATE)
    if not path.exists():
        import boto3

        prefix = states.s3_nhd_mask_prefix(STATE) + "/"
        s3 = boto3.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=states.S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                name = obj["Key"][len(prefix):]
                if name and "/" not in name:
                    states.nhd_mask_dir(STATE).mkdir(parents=True, exist_ok=True)
                    s3.download_file(states.S3_BUCKET, obj["Key"], str(states.nhd_mask_dir(STATE) / name))
    return path if path.exists() else None


@functools.lru_cache(maxsize=1)
def _nhd_mask():
    import geopandas as gpd

    path = _ensure_nhd_mask_local()
    return None if path is None else gpd.read_file(path)


def target_geometry_3857(county_geom_4326, use_mask: bool = True):
    """Area to fetch, in EPSG:3857: buffered county, intersected with the
    NHD mask buffer when the mask exists. Returns (geometry, mask_used)."""
    import geopandas as gpd
    import shapely

    county = gpd.GeoSeries([county_geom_4326], crs=4326)
    # buffer in a metric equal-area CRS so COUNTY_BUFFER_M is ground metres
    target = county.to_crs(5070).buffer(COUNTY_BUFFER_M)
    mask = _nhd_mask() if use_mask else None
    mask_used = False
    if mask is not None:
        xmin, ymin, xmax, ymax = target.to_crs(mask.crs).total_bounds
        pad = 2000 / mask.crs.axis_info[0].unit_conversion_factor
        parts = [shapely.clip_by_rect(g, xmin - pad, ymin - pad, xmax + pad, ymax + pad) for g in mask.geometry.values]
        parts = [p for p in parts if not p.is_empty]
        near = (gpd.GeoSeries(parts, crs=mask.crs).to_crs(5070).buffer(MASK_BUFFER_FT * 0.3048006).union_all()
                if parts else shapely.Polygon())
        target = gpd.GeoSeries([target.union_all().intersection(near)], crs=5070)
        mask_used = True
    geom = target.to_crs(NATIVE_EPSG).union_all()
    shapely.prepare(geom)
    return geom, mask_used


@dataclass(frozen=True)
class RawTileJob:
    rx: int  # raw tile index: WMTS col // RAW_TILES
    ry: int
    blocks: Tuple[Tuple[int, int], ...]  # (block_row, block_col) within the raw tile

    @property
    def filename(self) -> str:
        return f"ia_ev_{NATIVE_EPSG}_z{ZOOM}_{self.rx}_{self.ry}.tif"

    @property
    def col0(self) -> int:
        return self.rx * RAW_TILES

    @property
    def row0(self) -> int:
        return self.ry * RAW_TILES

    def tiles(self, block: Tuple[int, int]) -> List[Tuple[int, int]]:
        br, bc = block
        c0 = self.col0 + bc * BLOCK_TILES
        r0 = self.row0 + br * BLOCK_TILES
        return [(c0 + i, r0 + j) for j in range(BLOCK_TILES) for i in range(BLOCK_TILES)]


def plan_raw_tiles(target_3857) -> List[RawTileJob]:
    """Raw tiles (with their needed blocks) covering `target_3857`."""
    import numpy as np
    import shapely

    if target_3857.is_empty:
        return []
    xmin, ymin, xmax, ymax = target_3857.bounds
    block_m = BLOCK_TILES * TILE_M
    bc0 = math.floor((xmin + WEB_MERC_HALF) / block_m)
    bc1 = math.floor((xmax + WEB_MERC_HALF) / block_m)
    br0 = math.floor((WEB_MERC_HALF - ymax) / block_m)
    br1 = math.floor((WEB_MERC_HALF - ymin) / block_m)
    cols, rows = np.meshgrid(np.arange(bc0, bc1 + 1), np.arange(br0, br1 + 1))
    cols, rows = cols.ravel(), rows.ravel()
    left = -WEB_MERC_HALF + cols * block_m
    top = WEB_MERC_HALF - rows * block_m
    hits = shapely.intersects(target_3857, shapely.box(left, top - block_m, left + block_m, top))

    by_raw: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for gc, gr in zip(cols[hits].tolist(), rows[hits].tolist()):
        by_raw.setdefault((gc // BLOCKS_PER_SIDE, gr // BLOCKS_PER_SIDE), []).append(
            (gr % BLOCKS_PER_SIDE, gc % BLOCKS_PER_SIDE))
    return [RawTileJob(rx, ry, tuple(sorted(b))) for (rx, ry), b in sorted(by_raw.items(), key=lambda kv: kv[0][::-1])]


# ---------------- tile fetch ----------------

class _EmptyTile(Exception):
    pass


def _get_tile_once(session: requests.Session, url: str):
    """RGB uint8 (256, 256, 3) array, or raise _EmptyTile / a retryable error."""
    import numpy as np
    from PIL import Image

    r = session.get(url, timeout=REQUEST_TIMEOUT)
    if r.status_code == 404 or (r.status_code == 500 and not r.content):
        raise _EmptyTile(r.status_code)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"not an image (content-type {r.headers.get('content-type')})")
    im = Image.open(io.BytesIO(r.content))
    im.load()
    if im.size != (TILE_PX, TILE_PX):
        raise RuntimeError(f"unexpected tile size {im.size}")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        arr = np.asarray(im)
        rgb = arr[..., :3].copy()
        transparent = arr[..., 3] == 0
    else:
        rgb = np.asarray(im.convert("RGB")).copy()
        transparent = None
    # NoData 0 is per band in GDAL, so ANY zero channel must be lifted, not
    # just all-black pixels, or e.g. (28, 12, 0) shows blue as NoData.
    rgb[rgb == 0] = 1
    if transparent is not None:
        rgb[transparent] = 0
    return rgb


def fetch_tile(session: requests.Session, layers: Sequence[Layer], col: int, row: int):
    """(layer identifier, RGB array) from the first layer with imagery at
    (col, row), or (None, None) if none has any."""
    for lyr in layers:
        if not lyr.may_have(col, row):
            continue
        url = lyr.tile_url(col, row)
        empties = 0
        last: Optional[Exception] = None
        for attempt in range(ATTEMPTS):
            try:
                return lyr.identifier, _get_tile_once(session, url)
            except _EmptyTile:
                empties += 1
                if empties >= EMPTY_CONFIRMATIONS:
                    break
            except (requests.RequestException, RuntimeError, OSError, ValueError) as e:
                last = e
                _backoff(attempt)
        else:
            raise RuntimeError(f"tile z{ZOOM}/{col}/{row} ({lyr.identifier}): {last}")
    return None, None


# ---------------- raw tile write ----------------

def _tile_tags(year: int, layers: Sequence[Layer]) -> Dict[str, str]:
    return {
        "EV_IMAGERY_YEAR": str(year),
        "EV_LAYERS": ",".join(lyr.identifier for lyr in layers),
        "EV_ZOOM": str(ZOOM),
        "EV_BLOCK_TILES": str(BLOCK_TILES),
    }


def _blocks_str(blocks) -> str:
    return ";".join(f"{r},{c}" for r, c in blocks)


def _is_complete_tile(path: Path, job: RawTileJob, tags: Dict[str, str]) -> bool:
    """True if `path` was fully written with the same source settings and
    already covers every block `job` needs (a file fetched for a larger area,
    e.g. before the NHD mask existed, is reused)."""
    import rasterio

    try:
        with rasterio.open(path) as ds:
            t = ds.tags()
            have = {tuple(int(v) for v in b.split(",")) for b in t.get("EV_REQUESTED_BLOCKS", "").split(";") if b}
            return (
                ds.width == RAW_PX and ds.height == RAW_PX and ds.count == 3
                and ds.crs is not None and ds.crs.to_epsg() == NATIVE_EPSG
                and all(t.get(k) == v for k, v in tags.items())
                and set(job.blocks) <= have
            )
    except Exception:
        return False


def download_raw_tile(
    session: requests.Session, pool: ThreadPoolExecutor, job: RawTileJob,
    layers: Sequence[Layer], year: int, dest_dir: Path,
) -> Tuple[str, int, int]:
    """Fetch `job` into dest_dir/job.filename.
    Returns (downloaded|skipped|empty|failed, tiles with imagery, empty tiles)."""
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    tags = _tile_tags(year, layers)
    dest = dest_dir / job.filename
    if dest.exists():
        if _is_complete_tile(dest, job, tags):
            return "skipped", 0, 0
        dest.unlink()

    left, _, _, top = tile_bounds(job.col0, job.row0)
    profile = {
        "driver": "GTiff", "width": RAW_PX, "height": RAW_PX, "count": 3, "dtype": "uint8",
        "nodata": 0, "crs": CRS.from_epsg(NATIVE_EPSG), "transform": from_origin(left, top, RES_M, RES_M),
        "tiled": True, "blockxsize": TILE_PX, "blockysize": TILE_PX,
        "compress": "DEFLATE", "predictor": 2, "interleave": "pixel", "photometric": "RGB",
        "sparse_ok": True, "BIGTIFF": "IF_SAFER",
    }
    filled_blocks = set()
    used_layers: Dict[str, int] = {}
    n_img = n_empty = 0
    futures = {}
    tmp = dest.with_name(dest.name + f".part{threading.get_ident()}")
    try:
        with rasterio.open(tmp, "w", **profile) as out:
            out.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
            for block in job.blocks:
                for col, row in job.tiles(block):
                    futures[pool.submit(fetch_tile, session, layers, col, row)] = (block, col, row)
            for fut in as_completed(futures):
                block, col, row = futures[fut]
                layer_id, rgb = fut.result()
                if rgb is None:
                    n_empty += 1
                    continue
                n_img += 1
                filled_blocks.add(block)
                used_layers[layer_id] = used_layers.get(layer_id, 0) + 1
                out.write(np.moveaxis(rgb, -1, 0),
                          window=Window((col - job.col0) * TILE_PX, (row - job.row0) * TILE_PX, TILE_PX, TILE_PX))
            out.update_tags(
                **tags,
                EV_REQUESTED_BLOCKS=_blocks_str(job.blocks),
                EV_LAYER_TILE_COUNTS=",".join(f"{k}={v}" for k, v in sorted(used_layers.items())),
                VALID_WINDOWS=";".join(f"{c * BLOCK_PX},{r * BLOCK_PX},{BLOCK_PX},{BLOCK_PX}"
                                       for r, c in sorted(filled_blocks)),
            )
        if not filled_blocks:
            return "empty", 0, n_empty
        os.replace(tmp, dest)
        return "downloaded", n_img, n_empty
    except Exception as e:
        for f in futures:
            f.cancel()
        print(f"  ✗ {job.filename}: {e}", flush=True)
        return "failed", n_img, n_empty
    finally:
        tmp.unlink(missing_ok=True)


# ---------------- public api ----------------

def download_area(
    target_3857, dest_dir: Path, layers: Sequence[Layer], year: int, *,
    label: str, concurrency: Optional[int] = None,
) -> Dict:
    """Fetch every raw tile needed to cover `target_3857` (EPSG:3857) into dest_dir."""
    dest_dir = Path(dest_dir)
    ensure_dir(dest_dir)
    jobs = plan_raw_tiles(target_3857)
    n_blocks = sum(len(j.blocks) for j in jobs)
    n_tiles = n_blocks * BLOCK_TILES ** 2
    conc = concurrency or _concurrency()
    print(f"{label}: {len(jobs)} raw tiles, {n_blocks} blocks, {n_tiles} z{ZOOM} tiles to check "
          f"(concurrency {conc}; layers {[lyr.identifier for lyr in layers]})", flush=True)

    session = make_wmts_session(conc)
    counts = {"downloaded": 0, "skipped": 0, "empty": 0, "failed": 0}
    img_tiles = empty_tiles = 0
    failed_files: List[Tuple[str, str]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as http_pool, \
            ThreadPoolExecutor(max_workers=RAW_TILES_IN_FLIGHT) as raw_pool, \
            tqdm(total=len(jobs), unit="tile", desc=label) as pbar:
        pending = {}
        it = iter(jobs)
        while True:
            while len(pending) < RAW_TILES_IN_FLIGHT * 2:
                job = next(it, None)
                if job is None:
                    break
                pending[raw_pool.submit(download_raw_tile, session, http_pool, job, layers, year, dest_dir)] = job
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                job = pending.pop(fut)
                try:
                    res, n_img, n_empty = fut.result()
                except Exception as e:
                    res, n_img, n_empty = "failed", 0, 0
                    print(f"  ✗ {job.filename}: {e}", flush=True)
                counts[res] += 1
                img_tiles += n_img
                empty_tiles += n_empty
                if res == "failed":
                    failed_files.append((job.filename, f"z{ZOOM} cols {job.col0}+, rows {job.row0}+"))
                pbar.update(1)
                pbar.set_postfix(dl=counts["downloaded"], skip=counts["skipped"], empty=counts["empty"],
                                 fail=counts["failed"], tps=f"{(img_tiles + empty_tiles) / max(1e-9, time.time() - t0):.0f}")

    fetched = img_tiles + empty_tiles
    if fetched and empty_tiles / fetched > 0.05:
        print(f"⚠ WARNING: {label}: {empty_tiles}/{fetched} requested z{ZOOM} tiles had no imagery "
              f"({100 * empty_tiles / fetched:.0f}%) - the EagleView layer may not cover the whole area.", flush=True)
    if failed_files:
        print(f"\n⚠ WARNING: {len(failed_files)}/{len(jobs)} raw tile download(s) FAILED for {label} - "
              f"re-run to retry (completed tiles are skipped):")
        for name, src in failed_files:
            print(f"    - {name}  <-  {src}")
    return {
        "output_dir": str(dest_dir),
        "native_epsgs": [NATIVE_EPSG],
        "source_tiles": len(jobs),
        "blocks": n_blocks,
        "total": len(jobs),
        **counts,
        "image_tiles": img_tiles,
        "empty_tiles": empty_tiles,
        "failed_files": failed_files,
    }


def download_6in_tiles(
    county: str,
    dest_dir: Path,
    max_workers: Optional[int] = None,
    imagery_year: Optional[int] = None,
) -> Dict:
    """Download an Iowa county's EagleView imagery (z20, RGB) into `dest_dir`
    as sparse EPSG:3857 GeoTIFFs; near the NHD mask only once it exists.

    `imagery_year` picks the acquisition (default: newest available).
    `max_workers` is ignored: request concurrency is DEFAULT_CONCURRENCY or
    $EAGLEVIEW_CONCURRENCY. Returns download stats ('year', 'failed', ...),
    matching the other states' fetchers.
    """
    county_geom = _county_geometry_4326(county)
    year, layers = select_layers(list_layers(), county_geom, imagery_year)
    target, mask_used = target_geometry_3857(county_geom)
    if not mask_used:
        print(f"⚠ WARNING: no IA NHD mask at {states.nhd_mask_path(STATE)} or in S3 - fetching the WHOLE "
              f"county instead of only near waterways.", flush=True)
    stats = download_area(target, dest_dir, layers, year,
                          label=f"{safe_name(county.strip())} EagleView z{ZOOM} ({year})")
    if not stats["downloaded"] and not stats["skipped"]:
        print(f"⚠ WARNING: IA/{county}: no EagleView {year} imagery found - nothing downloaded.", flush=True)
    return {
        "county": county,
        "year": year,
        "year_source": "specified" if imagery_year is not None else "newest available",
        "layers": [lyr.identifier for lyr in layers],
        "mask_aware": mask_used,
        **stats,
    }
