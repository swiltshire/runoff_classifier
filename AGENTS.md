# AGENTS.md - working notes for AI agents on this repo

## Environment
- Runs directly on a SageMaker instance (ml.g4dn.12xlarge: 4x T4 16 GB, 48 vCPU,
  ~6 TB local NVMe). Project root: `/home/sagemaker-user/runoff_classifier`.
- S3 is the permanent store: `s3://sagemaker-gst-stage.sharing/serge-wiltshire/runoff-classifier-data/`.
  Local `data/` and `outputs/` are git-ignored caches.
- Python env is the conda env **`vrt`** (`/home/sagemaker-user/.conda/envs/vrt`, also
  the "Python (vrt)" Jupyter kernel). Activate it properly
  (`source /opt/conda/etc/profile.d/conda.sh && conda activate vrt`); calling
  `.../envs/vrt/bin/python` directly skips `PROJ_DATA` and GDAL then misreads CRSs.
  The base `/opt/conda` env lacks geopandas etc.
- Long jobs (chip prep, statewide inference) run detached via `nohup python -u ...`
  with logs in `outputs/{STATE}/logs/`, not in a notebook kernel.

## Project shape
- Trained instance-segmentation model (`train_multicounty`) detects landscape features
  in 6-inch aerial imagery; we only care about agricultural fields next to waterways
  (NHD mask restricts the search area).
- Everything state-specific lives in `src/utils/states.py` (`StateConfig`, paths,
  S3 keys). One notebook per state: `notebooks/pipeline_{STATE}.ipynb`.
- Raw imagery fetchers: `src/utils/imagery_sources.py` dispatches on
  `StateConfig.imagery_source` (IN -> `indiana_cogs.py`). A fetcher writes GeoTIFF tiles
  in any projected CRS into `dest_dir` and returns `{"year", "failed", ...}`.
- Chips: `src/utils/prepare_reprojected_tiles.py` (driver `scripts/prepare_canonical_mosaic.py`).
  Raw tiles grouped by native EPSG -> VRT mosaic -> warped VRT in the state's canonical
  CRS at 0.5 ft -> 8192 px chips on an origin-anchored grid, cached in S3 as
  `canonical_mosaic/{native_epsg}/chips/chip_{native_epsg}_r{row}_c{col}.tif`, plus
  per-county manifests. Raw tiles are archived to `{STATE}/raw_tile_archive/{county}/`
  and deleted locally. Pixel value 0 in all bands = NoData.
- Inference: `scripts/inference.py` / `scripts/run_statewide_inference.py`; uses bands
  1-3 (RGB) of the 4-band chips.

## Indiana (done)
- Canonical CRS EPSG:2968, imagery = IN 6-inch 4-band tiles (~90 MB each; raw archive
  e.g. Adams = 151 GB). Statewide inference complete.

## Illinois (in progress) - see "IL imagery" below
- Canonical CRS: EPSG:3435 (NAD83 / Illinois East ftUS), set in `states.py`.
- Fetcher: `src/utils/illinois_isgs.py` (`imagery_source="illinois_isgs"`).
  - User decisions (2026-11-02): fetch **mask-aware** (only 1000 ft blocks within 300 ft of the NHD mask), **RGB only** (no NIR), lossless.
  - IL chips are therefore 3-band and NoData away from waterways.
  - Raw tiles are sparse GeoTIFFs `il2025_{epsg}_{Name}.tif`. Tags record block size, buffer and bands; a mismatch triggers a re-fetch.
- NHD mask already in S3: `IL/nhd_mask/nhd_mask_il.*`. It is 2 huge polygons (30M vertices, UTM 16N) and covers ~2% of IL area but touches 80% of 5000 ft tiles.
- Missing Chicago-area counties are acceptable (the study targets agricultural fields).
  Pass `--skip Cook,DuPage,Lake` to the statewide driver, since they yield no chips and would be logged as failures.
- `prepare_reprojected_tiles.tile_data_bounds()` honors a `VALID_WINDOWS` tag, so sparse tiles
  only claim chips where they have data. Untagged tiles (IN) are unchanged.
- Putnam end-to-end test (2026-11-02):
  - 177 tiles / 1731 blocks; download took 6.5 to 14 min depending on ISGS load. Whole chip run took 18 to 45 min.
  - 266 chips (3-band, EPSG:3435, 0 blank). Raw archive 9.5 GB.
  - Inference took 8.9 min and gave 26 detections (15 per 100 sq mi), comparable to hilly IN counties (Ohio, Vermillion).
  - Test output is in `outputs/IL/_test_inference/`, not the real inference dir.
- Ford end-to-end test (2026-11-02), written to the REAL output dir:
  - 7556 blocks; chips took 60 min (~10 Mpx/s, ISGS busy). 999 chips, 0 blank.
  - Inference took 105 min: ~55 min building/caching the two full-res masks (137 + 120 GB .npy), ~51 min on the model.
  - 1904 detections (392 per 100 sq mi, median score 0.975), in line with Benton/Newton/Jasper IN.
  - Culverts and tile inlets are proportionally lower than in IN; worth a visual check.
- Statewide driver now prefetches the next batch's chips during inference (`--no_prefetch` to disable).
  Estimate ~6-7 days for IL, bounded by inference (~1.75 h/county).
- Detection gpkgs are NOT uploaded by the driver (same as IN). The user uploads them manually at the
  end with the "Upload final county detections to S3" cell in `pipeline_{STATE}.ipynb`. The first 11 IL
  counties (Adams..Champaign + Ford) were uploaded 2026-11-03.

### IL imagery: ISGS "Illinois 911 Aerial Acquisition" (2025)
- Page: https://clearinghouse.isgs.illinois.edu/data/imagery/illinois-911-aerial-acquisition/
- Only access is 8 ArcGIS ImageServers (no bulk download):
  `https://data.isgs.illinois.edu/arcgis/rest/services/Imagery/IL_Blk{1-4}_{East|West}_2025/ImageServer`
- 6-inch, 4-band (R,G,B,NIR), U8. Native CRS per service: **East = EPSG:3435,
  West = EPSG:3436** (verified via item `/info`). Service-level metadata reports 3857;
  ignore that.
- Catalog items (`/query`, `Category=1`) are 5000x5000 ft tiles (10000x10000 px) on the
  state grid. Locate them from the footprint (queried in native SR, ~2 ft off due to
  3857 storage; snap the centroid) or from item `/info` extent. **Don't parse `Name`**:
  it is `{xmin/1000}{ymin/1000:04d}` with no zero-padding of x, so `9451355` means
  x=945000 (this broke the first Ford run). Item counts: B1E 4494, B1W 9781, B2E 6702,
  B2W 9204, B3E 6381, B3W 7486, B4E 9104, B4W 6544.
- Download = `exportImage` with `f=json` (returns an `href` to a rendered file; `f=image`
  returned an HTML error), `bboxSR=imageSR=native`, `size` at 0.5 ft,
  `mosaicRule={"mosaicMethod":"esriMosaicLockRaster","lockRasterIds":[OBJECTID]}`,
  `format=tiff&compression=LZ77` (lossless LZW, pixel-identical, ~27% smaller).
  Max 15000 x 4100 px per request. The `download` operation (advertised on some
  services) fails server-side ("Transformation is unavailable").
- Throughput is server-bound: about 16-20 Mpx/s aggregate, which is roughly flat
  beyond ~16 concurrent requests. 1000 ft blocks get about the same px/s as full strips.
  Full statewide = 6e12 px (~3.5 days); mask-aware is ~36% of that.
- East and West services overlap (~200-350 km2 per block pair along the zone boundary).
  The fetcher picks each county's majority zone and adds other-zone tiles only for gaps.
- Coverage (footprints vs TIGER 2024): 95 counties >= 99.99%. Not flown (Chicago area,
  acceptable for this project): Cook 0%, DuPage 0%, Lake 0%, McHenry 1%, Will 4%,
  Kane 4%, Kendall 20%.
- Server is a university host; it timed out under long sequential catalog paging.
  Use retries/backoff and modest concurrency.
