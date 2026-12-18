#!/bin/bash
# From Nevis: status of the C syntheses on cleopatra and fetch of the finished reports.
#   bash cleo/fetch.sh <design> [<design> ...]     exit code 0 when every design has synth.done
D=${D:-/nevis/riverside/data/sc5303/RAD/E2E4RAD/scratch/sparse_designs}
R=/mnt/storage1/RAD/E2E4RAD/cost_model/designs_sparse
SSH="ssh -o BatchMode=yes cleopatra"
all=0
for d in "$@"; do
  if $SSH "test -f $R/$d/synth.done"; then
    $SSH "tar cf - -C $R $d/reports $d/synth.log $d/synth.done" | tar xf - -C "$D"
    echo "$d: $(cat "$D/$d/synth.done")"
  else
    echo "$d: running"; all=1
  fi
done
exit $all
