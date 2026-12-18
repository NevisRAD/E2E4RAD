#!/bin/bash
# From Nevis: stage hls4ml sparse-student projects on cleopatra and start their C synthesis there (detached).
#   bash cleo/synth.sh <design> [<design> ...]        HLS_TIMEOUT=4h by default
# Designs: $D/<design> (hls.py).  When <design>/synth.done exists on cleopatra, fetch the reports with fetch.sh.
D=${D:-/nevis/riverside/data/sc5303/RAD/E2E4RAD/scratch/sparse_designs}
R=/mnt/storage1/RAD/E2E4RAD/cost_model/designs_sparse
W=/workspace/E2E4RAD/cost_model/designs_sparse
HERE=$(cd "$(dirname "$0")" && pwd)
SSH="ssh -o BatchMode=yes cleopatra"
$SSH "mkdir -p $R" || exit 1
tar cf - -C "$HERE" run_hls4ml.sh | $SSH "tar xf - -C $R" || exit 1
tar cf - -C "$D" --exclude='*.so' --exclude='*.npy' --exclude='reports' --exclude='synth.*' \
    --exclude='myproject_prj' "$@" | $SSH "tar xf - -C $R" || exit 1
for d in "$@"; do $SSH "rm -f $R/$d/synth.done"; done
$SSH "docker exec -d -e HLS_TIMEOUT=${HLS_TIMEOUT:-4h} peaceful_elgamal bash -lc 'bash $W/run_hls4ml.sh $* > $W/run_\$(date +%m%d_%H%M%S).log 2>&1'"
echo "started on cleopatra: $*"
