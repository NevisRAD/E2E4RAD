#!/bin/bash
# C synthesis (Vitis HLS 2023.1) of hls4ml sparse-student projects, inside the peaceful_elgamal docker on cleopatra.
# Started by synth.sh; the designs (hls.py) are in /workspace/E2E4RAD/cost_model/designs_sparse and run in parallel.
# Per design: synth.log, synth.done (exit code + seconds), reports/ (csynth .rpt / .xml of the top and every module).
# HLS_TIMEOUT (default 4h) stops a design that does not converge.
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null
cd /workspace/E2E4RAD/cost_model/designs_sparse || exit 1
for d in "$@"; do
  (
    cd "$d" || exit 1
    printf 'array set opt {\n    reset      1\n    csim       0\n    synth      1\n    cosim      0\n    validation 0\n    export     0\n    vsynth     0\n    fifo_opt   0\n    pnr        0\n}\n' > build_opt.tcl
    rm -rf synth.done reports
    t0=$(date +%s)
    timeout "${HLS_TIMEOUT:-4h}" vitis_hls -f build_prj.tcl > synth.log 2>&1
    rc=$?
    mkdir -p reports
    cp myproject_prj/solution1/syn/report/*.rpt myproject_prj/solution1/syn/report/*.xml reports/ 2>/dev/null
    echo "exit $rc seconds $(( $(date +%s) - t0 )) $(date +%T)" > synth.done
  ) &
done
wait
