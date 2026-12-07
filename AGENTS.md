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
  `StateConfig.imagery_source` (IN -> `indiana_cogs.py`, IL -> `illinois_isgs.py`,
  IA -> `iowa_eagleview.py`, OH -> `ohio_osip.py`, WI -> `wisconsin_dnr.py`). A fetcher writes GeoTIFF tiles
  in any projected CRS into `dest_dir` and returns `{"year", "failed", ...}`.
- Chips: `src/utils/prepare_reprojected_tiles.py` (driver `scripts/prepare_canonical_mosaic.py`).
  Raw tiles grouped by native EPSG -> VRT mosaic -> warped VRT in the state's canonical
  CRS at 0.5 ft -> 8192 px chips on an origin-anchored grid, cached in S3 as
  `canonical_mosaic/{native_epsg}/chips/chip_{native_epsg}_r{row}_c{col}.tif`, plus
  per-county manifests. Raw tiles are archived to `{STATE}/raw_tile_archive/{county}/`
  and deleted locally. Pixel value 0 in all bands = NoData.
- GDAL applies nodata 0 **per band**, so a real pixel such as (3, 2, 0) shows blue as NoData
  (white in ArcGIS). Both the IA and IL fetchers lift any 0 channel of a real pixel to 1, and
  `_crop_and_cache_chip` does the same via `lift_zero_channels()` for chips cut from older raw
  tiles. Chips cached before 2026-11-09 are fixed in place with
  `scripts/repair_zero_channel_chips.py` (resumable journal in `outputs/{STATE}/logs/`).
  Inference reads raw values without masking, so detections are unaffected (0 vs 1 out of 255).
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

## Iowa (skeleton, EVALUATING imagery) - set up 2026-11-06
- `StateConfig` IA: FIPS 19, 99 counties (TIGER 2024), `imagery_source="iowa_eagleview"`,
  canonical CRS **EPSG:3418 (Iowa South ftUS), provisional** - the user hasn't decided.
  Either Iowa zone is within 0.08% scale error statewide. Chip S3 keys omit the canonical
  CRS, so purge `IA/canonical_mosaic/` before changing it.
- Imagery: EagleView (Pictometry CONNECT) WMTS **trial endpoint, Cedar County only**; the org
  is deciding whether to buy. The URL embeds an account key: never commit it. It lives in
  `$EAGLEVIEW_WMTS_URL` or `data/IA/eagleview_wmts_url.txt` (git-ignored).
  - Layers per county x year ("IACEDA26-MOSAICS (IACEDA003) (2026 EagleView Mosaic)"):
    Cedar has 2016/2019/2023/2026 (spring leaf-off). The 2008 "Custom Mosaic" is
    non-Pictometry and is skipped.
  - EPSG:3857 / GoogleMapsCompatible only, 256 px RGB PNG, no alpha. z20 = ~0.37 ft at Iowa
    latitudes; z21 (2026) is visibly upsampled; z19 = 0.73 ft is too coarse. Fetch z20; the chip
    warp (cubic) resamples to 0.5 ft.
  - Quirks: missing imagery inside a layer's extent = HTTP 500 with an empty body (CloudFront),
    and 404 outside it; `utils.common.make_session()` would retry those 8x, so the fetcher uses
    its own session. `TileMatrixSetLimits` rows/cols are transposed. urllib's UA gets 403.
  - Throughput scales with concurrency: ~250 tiles/s at 64, no throttling seen. Default is 48
    (`EAGLEVIEW_CONCURRENCY`).
- No IA NHD mask yet (user: "later"). The fetcher becomes mask-aware automatically once
  `IA/nhd_mask/nhd_mask_ia.*` is in S3; until then it fetches the whole county (Cedar ~1.9M
  tiles, ~3 h). `pipeline_IA.ipynb` drops `--mask_path` when the mask is missing;
  `run_statewide_inference.py` still requires it.
- Scratch end-to-end test (2026-11-06, no S3 writes; output in `outputs/IA/_test_eagleview/`):
  - 2x2 chips (8192 ft square) near -91.00, 41.85 in Cedar, 2026 layer. Fetch: 9088 tiles in 44 s,
    0 empty/failed. Chips: 3-band EPSG:3418, 0.5 ft, no NoData, seamless.
  - Inference (4 GPUs, no NHD mask) took 61 s: 31 detections (27 Bank_Erosion along channels,
    3 Tile_Outlet, 1 Tile_Inlet). Bank erosion looked right; tile classes need a visual check.
- Cedar full test run (2026-11-06) with a Cedar-only test NHD mask from the user (`CedarMask80`,
  5034 polygons, UTM 15N), installed LOCALLY ONLY as `data/IA/nhd_mask/nhd_mask_ia.*` (not in S3;
  other IA counties would fetch nothing until it's replaced by a statewide mask):
  - Driver: `run_statewide_inference.py --state IA --counties Cedar --out_dir outputs/IA/_test_inference`. Took 3.2 h end to end.
  - Mask-aware fetch: 1582 raw tiles / 12776 blocks (43% of the county), ~215 tiles/s, 0 failed. 1000 chips (3 blank, all far from the mask).
  - Inference took 44 min: 2685 detections (461 per 100 sq mi, median score 0.94). Classes: Bank_Erosion 2375,
    Tile_Outlet 126, Spillway 90, Tile_Inlet 58, Culvert_Structure 36.
  - Chips/manifest (provisional EPSG:3418) and raw trial imagery are in S3 under `IA/`. Detections were not uploaded.

## Ohio (in progress) - set up 2026-11-25
- `StateConfig` OH: FIPS 39, 88 counties (TIGER 2024), canonical CRS **EPSG:3753** (Ohio North ftUS,
  the service's own CRS), `imagery_source="ohio_osip"` (`src/utils/ohio_osip.py`).
- NHD mask in S3: `OH/nhd_mask/nhd_mask_oh.*` (uploaded by the user 2026-11-25). It has 95k Polygon Z features
  in EPSG:3857; the fetcher queries it via a spatial index.
- User decisions (2026-11-25):
  - (1) one raster per county: the newest raster covering the whole county; partial overlays are ignored.
  - (3) EPSG:3753.
  - (4) 3-inch and finer counties use the server's 6-inch overview (fast) rather than native download plus local resampling.
  - (5) test Wood, then Hardin.
  - (6) concurrency to be tuned from the tests.
- Imagery: `https://maps.ohio.gov/image/rest/services/osip_most_current/ImageServer` (public).
  - 97 active (Category=1) rasters: 83 county codes plus `COLUMBUS_2025` (Franklin), plus partial overlays (`LOG_2025`, `HAN_2025`, Mansfield 1in, Dublin, Avon, Monroe city). 28 are inactive (Category=5).
  - Names carry the year (`woo_2025`, `har_2024_3in`, `san_2020_1_5in`). Native CRS and pixel size come from item `/info`.
  - `exportImage` with `esriMosaicLockRaster` works even though the service only advertises ByAttribute. Outside the locked raster pixels are 0.
  - Max request is 15000x4100 px. Asking for 0.5 ft over a finer raster returns the 6-inch overview, and `interpolation` is ignored.
  - The cached tile service (`osip_most_current_cache`) is web-mercator JPEG, so it is rejected.
- Selection is by footprint coverage of the TIGER polygon. A raster qualifies at >= 98% of the best raster's coverage; Lake Erie counties' polygons include water, so Lake is only 27%.
  - Ties go to the newest year, then the finer resolution.
  - The statewide dry run picked one raster per county as expected: Columbiana col_2025 over col_2017, Logan log_2019_3in over the partial LOG_2025, Franklin COLUMBUS_2025, Sandusky SAN_2025 (1.5in).
  - **Fairfield `fai_2025` reports a 1 ft native pixel** (coarser than 6-inch; the 2024 3in raster is inactive). Worth checking before trusting Fairfield results.
- Fetch: 5000 ft tiles in the raster's native CRS. Only 1000 ft blocks within 300 ft of the mask AND touching the county
  +300 ft are fetched. Pixels outside the buffered county are zeroed, so border chips mostly carry each county's own year.
  - Tile files are `oh_{epsg}_{x}{y}.tif`; tags record the raster. A different raster or setting triggers a re-fetch, and stale `oh_*.tif` files are deleted.

- Throughput (2026-11-25):
  - Wood (native 6in): 22.9 Mpx/s at 16 concurrent.
  - Hardin (3in, served from the 6-inch overview) benchmark: 11.2-11.4 Mpx/s at 16 and 11.7-11.8 at 32. Doubling concurrency gains nothing, so the cap stays at 16.
  - Overview counties fetch at about half the speed of native 6-inch counties.
- Wood end-to-end test (2026-11-25, `outputs/OH/_test_inference/`):
  - woo_2025, 9598 blocks fetched in 27.9 min, 0 failed. 1026 chips (EPSG:3753); chip stage ~35 min.
  - Inference took 57 min (mask caches were already built by an interrupted first run, so they were reused).
  - 1848 detections (298 per 100 sq mi, median score 0.95): Tile_Outlet 1081, Bank_Erosion 675, Culvert 62, Spillway 24, Tile_Inlet 6.
  - Tile_Outlet-heavy, unlike IA/IL (Bank_Erosion-heavy). This is plausible for tiled lake-plain farmland but worth a visual check.
- Bug fixed during the Hardin test: fetch threads shared one prepared shapely geometry. GEOS builds prepared indexes lazily, so the threads raced and segfaulted (prefetch exit -11).
  - Each tile now gets its own unprepared county clip, built in the main thread.
  - Completed tiles were skipped on resume.
- Hardin end-to-end test (2026-11-25, `outputs/OH/_test_inference/`):
  - har_2024_3in served from the 6-inch overview, 5601 blocks at ~12 Mpx/s. 826 chips; chip stage 24.5 min including the end of the fetch.
  - Inference took 27 min: 1342 detections (285 per 100 sq mi, median score 0.95): Bank_Erosion 1164, Culvert 85, Tile_Outlet 48, Spillway 30, Tile_Inlet 15.
  - The rate is similar to Wood, but the class mix is the opposite (Wood is Tile_Outlet-heavy). Visually check Wood's Tile_Outlets.
- Blank edge chips (Wood 5, Hardin 17): VALID_WINDOWS used to list whole 1000 ft blocks, while pixels outside county+300 ft are zeroed, so edge blocks claimed empty chip cells.
  - Fixed: each window is now the pixel bbox of the block's clipped area. A geometry check showed the fix drops exactly those 22 cells and nothing else.
  - The 22 blank chips are still in S3 and the Wood/Hardin manifests. They're harmless (blank cache hits are re-cropped automatically).
- SageMaker auto-stop kills detached runs: the space's idle check polls the code editor's `/api/idle`,
  which reads `/tmp/.sagemaker-last-active-timestamp`. Remote-SSH sessions and background jobs don't
  update it (the 2026-11-28 OH statewide attempt died ~2.2 h in this way). `scripts/sagemaker_keepalive.sh`
  refreshes the file every 5 min while run_statewide_inference/prepare_canonical_mosaic is alive;
  launch it detached next to every statewide run.

## Wisconsin (set up, NOT RUN - waiting for the NHD mask) - set up 2026-12-07
- `StateConfig` WI: FIPS 55, 72 counties (TIGER 2024), canonical CRS **EPSG:2929** (NAD83(HARN) / Wisconsin
  Central ftUS), `imagery_source="wisconsin_dnr"` (`src/utils/wisconsin_dnr.py`), `notebooks/pipeline_WI.ipynb`
  (copy of OH, only cells 0 and 2 differ).
- User (2026-12-07): the mask will be uploaded to `WI/nhd_mask/nhd_mask_wi.*` in S3 later; don't run anything until then.
  The fetcher raises FileNotFoundError without it (no whole-county fallback).
- Imagery source search (2026-12-07):
  - WI DNR `DW_Imagery/EN_Image_Basemap_Latest_Leaf_Off/ImageServer` (public) is the only open statewide 6-inch-class source.
  - WisconsinView / GeoData@Wisconsin WROC 2023-25 downloads are 12-inch resampled mosaics. GeoData@Wisconsin's
    search is behind a Cloudflare challenge; its metadata is on GitHub in `OpenGeoMetadata/edu.wisc`.
  - NAIP is too coarse.
- DNR service facts:
  - One seamless 3-band U8 mosaic, EPSG:3071 (WTM, meters). The catalog is 4 regional mosaics plus overview items,
    so there's no per-raster selection and no LockRaster.
  - Year/resolution per county come from `EN_Image_Basemap_Latest_Leaf_Off_Index/MapServer/0`, matched spatially by
    largest overlap. Index names differ from TIGER ("Saint Croix"), and Great Lakes counties' coverage is 20-90% because
    TIGER includes the lake. All 72 counties resolve one-to-one.
  - Years 2018-2024. Resolution: 3-inch (11), 6-inch (53), 9-inch (Door), 12-inch (Chippewa, Douglas, Green, Kenosha,
    Kewaunee, Milwaukee, Sheboygan). Coarser counties are fetched anyway with a warning.
  - `exportImage` accepts bboxSR/imageSR=2929 and returns the exact requested extent, so the fetcher requests the
    canonical CRS directly (bilinear). Verified chips are pixel-identical to the raw tiles (no second resample).
  - Latency-bound: ~0.3 Mpx/s per 4 Mpx request (5-17 s each), 3.5 Mpx/s at 16 concurrent, 7.6 at 48. The default is 32
    (`WI_DNR_CONCURRENCY`); `max_workers` is ignored, as for IA.
- EPSG:2929 has negative northings south of ~43.8N. Tile names are `wi_2929_{x_kft}_{y_kft}.tif` (signed), and chip rows
  go negative (`chip_2929_r-87_c452.tif`); the grid math uses floor, so that's fine.
- Scratch test (2026-12-07, synthetic mask on the Grant County east line, /tmp only, nothing in S3):
  - 2 tiles / 12 blocks, county +300 ft clip and VALID_WINDOWS correct, rerun skipped both tiles.
  - Local chip stages produced 2 chips identical to the raw tiles.
- Rough statewide estimate: ~6e12 px at 0.5 ft for the whole state. If mask-aware is ~36% as in IL, that's ~3-5 days of
  fetching (3.3 days at 7.6 Mpx/s, ~5 at the default 32).
