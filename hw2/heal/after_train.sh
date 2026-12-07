#!/bin/bash
# runs after training: convert adapters to GGUF, evaluate, restart the vLLM service
cd ~/heal
until grep -q EXIT logs/train.log; do sleep 30; done
grep -q "EXIT 0" logs/train.log || { echo "training failed"; exit 1; }
for d in adapter ckpt_00300; do
  .venv/bin/python ~/llama.cpp/convert_lora_to_gguf.py results/lora_kd/$d --base ~/models/qwen38-student20 \
     --outtype f16 --outfile results/lora_kd/$d.gguf > logs/convert_$d.log 2>&1
done
cd ~/hw2
~/heal/.venv/bin/python ~/heal/eval_heal.py --out ~/heal/results/eval_heal.jsonl \
   --extra-lora q4_prune20_kd_step100=$HOME/heal/results/lora_kd/ckpt100.gguf q4_prune20_kd_step300=$HOME/heal/results/lora_kd/ckpt_00300.gguf
echo EVAL_DONE
systemctl --user start vllm-fp8.service
echo VLLM_STARTED
