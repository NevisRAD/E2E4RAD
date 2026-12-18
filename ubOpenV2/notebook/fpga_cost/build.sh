#!/bin/bash
# Usage: build.sh <design>  -> v++ link (xclbin, reuses the csynth .xo) + host, TARGET=hw
B=/mnt/storage1/RAD/E2E4RAD/fpga_builds; L=$B/logs/$1_build.log
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
cd $B/$1 || exit 1
echo "START $(date)" > $L
/usr/bin/time -v make all TARGET=hw >> $L 2>&1
echo "EXIT $? END $(date)" >> $L
