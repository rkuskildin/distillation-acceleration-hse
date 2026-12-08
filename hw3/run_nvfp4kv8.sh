#!/bin/bash
cd ~/hw3
systemctl --user stop vllm-fp8.service
rm -rf results/nvfp4_mtp3_kv8
./run_config.sh nvfp4_mtp3_kv8 full > logs/run3_nvfp4_mtp3_kv8.log 2>&1
tail -3 logs/run3_nvfp4_mtp3_kv8.log
systemctl --user start vllm-fp8.service
echo ALL_DONE
