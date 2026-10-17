#!/bin/bash
# run inside docker: gen_scale_all.sh <mode> "<run>:<tag>" ... -- <rf>:<prec> ...
# generates designs/<tag>_<rf>_<prec> for every run x config (skips existing design_meta.json)
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
cd /workspace/E2E4RAD/cost_model/code
mode=$1; shift
runs=(); while [ "$1" != "--" ]; do runs+=("$1"); shift; done; shift
for rt in "${runs[@]}"; do for cp in "$@"; do
  run=${rt%%:*}; tag=${rt#*:}; rf=${cp%%:*}; prec=${cp#*:}; n=${tag}_${rf}_${prec}
  if [ -f ../designs/$n/design_meta.json ]; then echo "skip $n"; continue; fi
  /workspace/venv/bin/python gen_scale.py $run $tag $rf $prec $mode > ../logs/${n}_gen.log 2>&1 && tail -1 ../logs/${n}_gen.log || echo "GENFAIL $n"
done; done
echo "GEN DONE $(date)"
