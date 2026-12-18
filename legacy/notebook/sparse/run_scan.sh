#!/bin/bash
# Run a training scan on the local GPUs, several runs per GPU (the models are small: about 1 s per epoch).
#   bash run_scan.sh scans/scan1.txt ["1 2 3"] [runs per GPU] [extra train.py options]
# Each line of the scan file: <run> <train.py options>.  Runs that already have a row in summary.csv are skipped.
# Logs: /nevis/riverside/data/sc5303/RAD/logs/sparse/train_<run>.log
SCAN=$1; GPUS=(${2:-1 2 3}); PER=${3:-3}; EXTRA=${4:---epochs 600}
SPY=/nevis/riverside/data/sc5303/conda_environments/envs/sparsepix/bin/python
LOG=/nevis/riverside/data/sc5303/RAD/logs/sparse
SUM=/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/anomaly_model/sparse/summary.csv
cd "$(dirname "$0")" || exit 1
export SPY LOG SUM EXTRA GPULIST="${GPUS[*]}"
grep -v -E '^\s*(#|$)' "$SCAN" | xargs -P $(( ${#GPUS[@]} * PER )) --process-slot-var=SLOT -I{} bash -c '
  set -- {}; run=$1; shift
  if [ -f "$SUM" ] && grep -q "^$run," "$SUM"; then echo "skip $run"; exit 0; fi
  g=($GPULIST); gpu=${g[$(( SLOT % ${#g[@]} ))]}
  CUDA_VISIBLE_DEVICES=$gpu $SPY train.py --run $run "$@" $EXTRA > $LOG/train_$run.log 2>&1
  echo "$run (gpu $gpu): $(grep -a "^FINAL" $LOG/train_$run.log | cut -c1-150)"'
