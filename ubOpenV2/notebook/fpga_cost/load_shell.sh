#!/bin/bash
# Load the xdma_4_1_202210_1 user partition on the U250 (needed after a reboot; see RAD_FPGA/README.md)
/opt/xilinx/xrt/bin/xbmgmt program --shell /lib/firmware/xilinx/12c8fafb0632499db1c0c6676271b8a6/partition.xsabin --device 0000:5e:00.0
