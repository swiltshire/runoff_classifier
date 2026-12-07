#!/bin/bash
# Keep a SageMaker Code Editor space alive while a statewide inference run is going.
#
# SageMaker decides idleness by polling the code-editor's /api/idle endpoint,
# which just reads /tmp/.sagemaker-last-active-timestamp. Only web-UI activity
# updates that file - a VS Code Remote-SSH session and detached background jobs
# do NOT - so the space would auto-stop mid-run (this killed the first OH
# statewide attempt on 2026-11-28 after ~2.2 h).
#
# This loop refreshes the timestamp every 5 min while a run_statewide_inference
# or prepare_canonical_mosaic process exists, then exits, letting the normal
# idle shutdown resume. Launch it detached alongside the run:
#   nohup scripts/sagemaker_keepalive.sh > outputs/keepalive.log 2>&1 &

STAMP=/tmp/.sagemaker-last-active-timestamp

while pgrep -f "run_statewide_inference|prepare_canonical_mosaic" > /dev/null; do
    printf '%s' "$(date -u +%Y-%m-%dT%H:%M:%S.000Z)" > "$STAMP"
    sleep 300
done
echo "$(date -u): no statewide/chip-prep process found - keepalive exiting"
