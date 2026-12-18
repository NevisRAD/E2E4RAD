#!/bin/bash
# Usage: profile_card.sh <design dir> <repeats>  -> host -r <repeats> (input repeated in memory), xbutil board power polled every 0.5 s
D=$1; R=${2:-20}; P=/tmp/power_$(basename $D).log
source /scratch/am_vitis/Vitis/2023.1/settings64.sh >/dev/null 2>&1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$XILINX_VIVADO/tps/lnx64/gcc-9.3.0/lib64:$LD_LIBRARY_PATH
pw() { /opt/xilinx/xrt/bin/xbutil examine --report electrical --device 0000:5e:00.1 2>/dev/null | awk "/^ *Power *:/{print \$3}"; }
: > $P; for i in $(seq 20); do echo "idle $(date +%s.%N) $(pw)" >> $P; sleep 0.5; done
( while true; do echo "run $(date +%s.%N) $(pw)" >> $P; sleep 0.5; done ) & POLL=$!
cd $D; echo "start $(date +%s.%N)" >> $P
timeout 1200 ./host -x ./build_hw_rel/kernel_wrapper.xclbin -i tb_data/all_inputs.dat -o /tmp/prof_out.dat -r $R 2>&1 | tee /tmp/host_$(basename $D).log | grep -E "throughput|Processed|samples in"
echo "end $(date +%s.%N)" >> $P; kill $POLL; wait $POLL 2>/dev/null
awk "\$1==\"idle\"&&\$3!=\"\"{i+=\$3;ni++} \$1==\"run\"&&\$3!=\"\"{r[nr++]=\$3} END{printf \"power idle %.2f W (n=%d); run samples n=%d, last-quarter mean \", i/ni, ni, nr; s=0;k=0; for(j=int(nr*3/4);j<nr;j++){s+=r[j];k++; if(r[j]>m)m=r[j]} printf \"%.2f W\\n\", s/k}" $P
