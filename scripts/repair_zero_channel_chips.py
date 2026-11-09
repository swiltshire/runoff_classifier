"""
One-off repair of canonical chips already cached in S3 whose real pixels have
a 0 in some (not all) bands. With per-band nodata 0, GDAL/ArcGIS treat that
band as NoData, so e.g. a dark (3, 2, 0) pixel renders white. The fetchers and
the chip crop now lift such channels to 1 (see
prepare_reprojected_tiles.lift_zero_channels); this script applies the same
fix to chips generated before that, in place, without re-fetching imagery.

Each chip is downloaded, fixed if needed, and re-uploaded to the same key;
local copies under data/{STATE}/counties/*/canonical_tiles/ are refreshed too.
Progress is journaled, so an interrupted run resumes where it left off.

Usage:
    nohup python -u scripts/repair_zero_channel_chips.py --state IL \
        > outputs/IL/logs/repair_zero_channels_$(date +%Y%m%d_%H%M%S).log 2>&1 &

    --counties Peoria,Ogle   only chips listed in those counties' manifests
    --keys KEY [KEY ...]     only these exact S3 keys (testing)
    --dry_run                count affected chips/pixels, change nothing
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for _p in (PROJECT_ROOT, SRC_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import states  # noqa: E402
from utils.prepare_reprojected_tiles import (  # noqa: E402
    S3_BUCKET,
    _s3,
    chip_context,
    download_from_s3,
    lift_zero_channels,
    upload_to_s3,
    validate_manifest,
)
from utils.states import STATES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Lift per-band zero values in cached canonical chips.")
    p.add_argument("--state", required=True, choices=sorted(STATES))
    p.add_argument("--counties", type=str, default=None,
                   help="comma-separated counties; default = every chip under the state's canonical prefix")
    p.add_argument("--keys", nargs="+", default=None, help="explicit chip S3 keys (overrides --counties)")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--workers", type=int, default=24)
    return p.parse_args()


def list_all_chip_keys(prefix: str):
    keys = []
    for page in _s3().get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=prefix + "/"):
        for obj in page.get("Contents", []):
            k = obj["Key"]
            if "/chips/" in k and k.endswith(".tif"):
                keys.append(k)
    return keys


def county_chip_keys(state: str, counties):
    keys = set()
    for county in counties:
        obj = _s3().get_object(Bucket=S3_BUCKET, Key=states.s3_manifest_key(state, county))
        keys.update(validate_manifest(state, county, json.loads(obj["Body"].read())))
    return sorted(keys)


def repair_one(key: str, scratch_dir: str, counties_dir: str, dry_run: bool):
    name = Path(key).name
    tmp = Path(scratch_dir) / f"{name}.{os.getpid()}"
    try:
        download_from_s3(tmp, S3_BUCKET, key)
        if dry_run:
            import numpy as np
            import rasterio
            with rasterio.open(tmp) as src:
                if src.nodata != 0:
                    return key, 0, 0
                arr = src.read()
            n = int(((arr == 0) & arr.any(axis=0)).any(axis=0).sum())
            return key, n, 0
        n = lift_zero_channels(tmp)
        refreshed = 0
        if n:
            upload_to_s3(tmp, S3_BUCKET, key)
            for local in Path(counties_dir).glob(f"*/canonical_tiles/{name}"):
                part = local.with_name(local.name + f".repair{os.getpid()}")
                shutil.copyfile(tmp, part)
                os.replace(part, local)
                refreshed += 1
        return key, n, refreshed
    finally:
        tmp.unlink(missing_ok=True)


def main():
    args = parse_args()
    ctx = chip_context(args.state)
    if args.keys:
        keys = args.keys
    elif args.counties:
        keys = county_chip_keys(args.state, [c.strip() for c in args.counties.split(",") if c.strip()])
    else:
        keys = list_all_chip_keys(ctx.canonical_prefix)

    log_dir = Path(PROJECT_ROOT) / "outputs" / ctx.state / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    journal = log_dir / ("repair_zero_channels_dryrun.jsonl" if args.dry_run else "repair_zero_channels.jsonl")
    done = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [k for k in keys if k not in done]
    print(f"[repair] {ctx.state}: {len(keys)} chip(s), {len(keys) - len(todo)} already journaled, "
          f"{len(todo)} to process{' (DRY RUN)' if args.dry_run else ''} -> {journal}", flush=True)

    scratch = ctx.chip_cache_dir / "_repair_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fixed_chips = fixed_px = errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool, journal.open("a") as jf:
        futs = {pool.submit(repair_one, k, str(scratch), str(ctx.counties_dir), args.dry_run): k for k in todo}
        for i, fut in enumerate(as_completed(futs), start=1):
            key = futs[fut]
            try:
                _, n, refreshed = fut.result()
            except Exception as e:
                errors += 1
                print(f"  ✗ {key}: {type(e).__name__}: {e}", flush=True)
                continue
            fixed_chips += n > 0
            fixed_px += n
            jf.write(json.dumps({"key": key, "pixels": n, "local_refreshed": refreshed}) + "\n")
            jf.flush()
            if i % 200 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} chips, {fixed_chips} affected, {fixed_px} px, {errors} errors, "
                      f"{el / 60:.1f} min elapsed, ~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    verb = "would fix" if args.dry_run else "fixed"
    print(f"[repair] done in {(time.time() - t0) / 60:.1f} min: {verb} {fixed_px} px in {fixed_chips} chip(s); "
          f"{errors} error(s){' - re-run to retry' if errors else ''}.", flush=True)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
