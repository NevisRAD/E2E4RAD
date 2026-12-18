#!/bin/bash
cd /workspace/E2E4RAD/cost_model/code
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
/workspace/venv/bin/python csim_full.py B_scale_qdeep_w1p5_d16_best_s0 qdeep_w1p5 mix8c2r4 widec1d2
/workspace/venv/bin/python csim_full.py B_scale_qdeep_w1_d16_best_s0 qdeep_w1 mix8c2 widec1d2
echo CSIM_ALL_DONE
