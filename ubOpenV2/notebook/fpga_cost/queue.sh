#!/bin/bash
# host: run csynth for designs (args) with at most 3 concurrent
cd /mnt/storage1/RAD/E2E4RAD/cost_model
printf "%s\n" "$@" | xargs -P 3 -I{} code/run_hls.sh {}
echo "QUEUE DONE $(date)" >> logs/queue.log
