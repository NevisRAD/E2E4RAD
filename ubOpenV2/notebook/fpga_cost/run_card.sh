#!/bin/bash
# Usage: run_card.sh <design> <small|full>  -> run the xclbin on the U250
# small: first 64 test images, from a scratch cwd whose tb_data reference has 64 lines (the host checks sizes)
B=/mnt/storage1/RAD/E2E4RAD/fpga_builds; D=$B/$1
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$XILINX_VIVADO/tps/lnx64/gcc-9.3.0/lib64:$LD_LIBRARY_PATH
if [ "$2" = small ]; then
  R=$B/small/run_$1; mkdir -p $R/tb_data; cd $R
  head -64 $D/tb_data/all_inputs.dat > tb_data/in.dat
  head -64 $D/tb_data/tb_output_predictions.dat > tb_data/tb_output_predictions.dat
  IN=tb_data/in.dat; OUT=tb_data/hw.dat; T=120
else
  cd $D; IN=tb_data/all_inputs.dat; OUT=tb_data/all_hw_results.dat; T=900
fi
rm -f $OUT; date
timeout $T $D/host -x $D/build_hw_rel/kernel_wrapper.xclbin -i $IN -o $OUT
echo "rc=$?"; date
[ -f $OUT ] && paste $OUT tb_data/tb_output_predictions.dat | awk "{d=\$1-\$2; if(d<0)d=-d; if(d>m)m=d; if(d>0.01)k++} END{print \"n=\" NR, \"max|hw-csim|=\" m, \"n>0.01=\" k+0}"
