#!/bin/bash
# Usage: run_hls.sh <design_name>   (on cleopatra host; Vitis HLS 2023.1 via v++ -c, same as paper build)
D=/mnt/storage1/RAD/E2E4RAD/cost_model/designs/$1
L=/mnt/storage1/RAD/E2E4RAD/cost_model/logs/$1_hls.log
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
cd $D || exit 1
echo "START $(date)" > $L
/usr/bin/time -v make hls TARGET=hw >> $L 2>&1
echo "EXIT $? END $(date)" >> $L
