#!/bin/bash
# Second pass after the freeze: FP8 KV-cache configs (now with CUDA 13 for FlashInfer JIT),
# per-request latency data for fp8 and fp8_mtp3, and the BF16 quality reference under a memory limit.
cd ~/hw3
systemctl --user stop vllm-fp8.service
run() { ./run_config.sh $1 $2 > logs/run2_$1.log 2>&1; tail -1 logs/run2_$1.log; }
run fp8_mtp3_kv8 full
run nvfp4_mtp3_kv8 full
run fp8_mtp3 latency
run fp8 latency
run bf16_offload quality
systemctl --user start vllm-fp8.service
echo ALL_DONE
