#!/bin/bash
# Second pass: token-level comparison AWQ vs FP8 on equal-length chunks, and n-gram speculation.
cd ~/final; systemctl --user stop vllm-fp8.service; sleep 5
~/heal/.venv/bin/python ds_chunks.py ds/chunks.jsonl
up() { ./serve.sh $1 > ds/serve_$1.log 2>&1 & PID=$!
  for i in $(seq 1 120); do curl -sf localhost:8090/health >/dev/null && return 0; kill -0 $PID 2>/dev/null || return 1; sleep 5; done; return 1; }
down() { kill $PID; wait $PID 2>/dev/null; sleep 5; }
for cfg in ds-fp8 ds-awq; do
  up $cfg && ~/heal/.venv/bin/python ~/hw3/kl_eval.py collect --model $cfg --chunks ds/chunks.jsonl --out ds/tokens_$cfg.npz > ds/kl_$cfg.log 2>&1; down
done
~/heal/.venv/bin/python ~/hw3/kl_eval.py compare --ref ds/tokens_ds-fp8.npz ds/tokens_ds-awq.npz > ds/compare_awq_vs_fp8.json 2>&1
if up ds-fp8-ngram; then
  python3 demo_speed.py --think --max-tokens 800 > recorded/ds-fp8-ngram_short.txt
  python3 demo_speed.py --think --context context_short.md -n 2 -q "Using the documentation in the context, explain in 5 bullet points how to build llama.cpp with CUDA." --max-tokens 600 > recorded/ds-fp8-ngram_long.txt
  down
else echo "ngram FAILED"; tail -5 ds/serve_ds-fp8-ngram.log; fi
# Qwen final config: record the demo outputs as a fallback for the defence
if up final; then
  python3 demo_speed.py --max-tokens 400 > recorded/final_short.txt
  python3 demo_speed.py --context context.md -n 2 -q "Using the documentation in the context, explain in 5 bullet points how to build llama.cpp with CUDA." --max-tokens 300 > recorded/final_long.txt
  python3 toolcall_test.py > recorded/final_toolcalls.txt
  down
fi
python3 toolcall_test.py --url http://127.0.0.1:8082 > /dev/null 2>&1 || true
systemctl --user start vllm-fp8.service
echo ALL_DONE
