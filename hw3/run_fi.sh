#!/bin/bash
cd ~/hw3
systemctl --user stop vllm-fp8.service
./run_config.sh fp8_mtp3_fi latency > logs/run4_fp8_mtp3_fi.log 2>&1
systemctl --user start vllm-fp8.service
echo ALL_DONE
