#!/bin/bash
# Bonus measurements: DeepSeek-R1-Distill-Qwen-32B on the RTX PRO 5000 with the HW3 methods.
# For each config: memory (vLLM log), live speed (demo_speed.py), token-level logprobs (kl_eval.py),
# GSM8K 200 questions with reasoning. Production vLLM must be stopped; restarted at the end.
cd ~/final; mkdir -p ds recorded
systemctl --user stop vllm-fp8.service
tmux kill-session -t srv 2>/dev/null; sleep 5
until [ -f ~/models/ds1p5b/config.json ] && grep -q DONE ~/hw3/logs/dl_ds_awq.log; do sleep 20; done
[ -f ds/chunks.jsonl ] || ~/heal/.venv/bin/python ds_chunks.py ds/chunks.jsonl
head -c 40000 context.md > context_short.md
for cfg in ds-fp8 ds-fp8-spec ds-awq; do
  echo "[$cfg] start $(date +%T)"
  ./serve.sh $cfg > ds/serve_$cfg.log 2>&1 &
  PID=$!
  for i in $(seq 1 120); do curl -sf localhost:8090/health >/dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 5; done
  if ! curl -sf localhost:8090/health >/dev/null; then echo "[$cfg] FAILED"; tail -5 ds/serve_$cfg.log; kill $PID 2>/dev/null; wait $PID 2>/dev/null; continue; fi
  grep -E "Model loading took|GPU KV cache size|Maximum concurrency" ds/serve_$cfg.log > ds/memory_$cfg.txt
  nvidia-smi --query-gpu=memory.used --format=csv,noheader >> ds/memory_$cfg.txt
  python3 demo_speed.py --think --max-tokens 800 > recorded/${cfg}_short.txt
  python3 demo_speed.py --think --context context_short.md -n 2 -q "Using the documentation in the context, explain in 5 bullet points how to build llama.cpp with CUDA." --max-tokens 600 > recorded/${cfg}_long.txt
  if [ $cfg != ds-fp8-spec ]; then
    ~/heal/.venv/bin/python ~/hw3/kl_eval.py collect --model $cfg --chunks ds/chunks.jsonl --out ds/tokens_$cfg.npz > ds/kl_$cfg.log 2>&1
    ~/hw3/.venv/bin/lm_eval run --model local-chat-completions \
      --model_args model=$cfg,base_url=http://127.0.0.1:8090/v1/chat/completions,num_concurrent=16,max_retries=3,tokenizer_backend=None \
      --tasks gsm8k --limit 200 --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=6000 \
      --output_path ds/lm_eval_$cfg > ds/gsm8k_$cfg.log 2>&1
  fi
  curl -s localhost:8090/metrics | grep -E "^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total" > ds/metrics_$cfg.txt
  echo "[$cfg] done $(date +%T)"
  kill $PID; wait $PID 2>/dev/null; sleep 5
done
~/heal/.venv/bin/python ~/hw3/kl_eval.py compare --ref ds/tokens_ds-fp8.npz ds/tokens_ds-awq.npz > ds/compare_awq_vs_fp8.json 2>&1
systemctl --user start vllm-fp8.service
echo ALL_DONE
