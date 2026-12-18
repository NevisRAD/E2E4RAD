#!/bin/bash
# run inside docker: generate all specs given as args (names)
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
cd /workspace/E2E4RAD/cost_model/code
for n in "$@"; do
  if [ -f ../designs/$n/design_meta.json ]; then echo "skip $n"; continue; fi
  /workspace/venv/bin/python gen.py ../specs/$n.json > ../logs/${n}_gen.log 2>&1 && tail -1 ../logs/${n}_gen.log || echo "GENFAIL $n"
done
