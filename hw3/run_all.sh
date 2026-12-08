#!/bin/bash
# Runs every step of the strategy one after another, then restarts the production service.
cd ~/hw3
systemctl --user stop vllm-fp8.service
for spec in "fp8 full" "fp8_noprefix latency" "fp8_mtp1 latency" "fp8_mtp2 latency" "fp8_mtp5 latency" \
            "fp8_mtp3_kv8 full" "nvfp4_mtp3 full" "nvfp4_mtp3_kv8 full" "bf16_offload full"; do
  set -- $spec
  [ -f results/$1/.done ] && continue
  ./run_config.sh $1 $2 > logs/run_$1.log 2>&1 && touch results/$1/.done
  tail -1 logs/run_$1.log
done
systemctl --user start vllm-fp8.service
echo ALL_DONE
