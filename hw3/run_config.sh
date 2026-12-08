#!/bin/bash
# One step of the HW3 strategy = one vLLM configuration, measured identically.
#
#   ./run_config.sh NAME [MODE]      MODE: full (default) | quality | latency
#
# Starts a private vLLM server on :8090 (the production service vllm-fp8 on
# :8082 must be stopped first: both need the whole GPU), then:
#   1. memory: KV-cache capacity reported by vLLM + nvidia-smi
#   2. quality: token-level comparison texts (kl_eval.py collect),
#               GSM8K (400 q, 5-shot) and IFEval (300 prompts), thinking off
#   3. latency/throughput: vllm bench serve on the agent-like workload
#      (28k-token prompts, 18k shared prefix, up to 768 new tokens) at
#      concurrency 1, 2, 4, 8; the prefix cache is reset before every level,
#      so only the shared prefix is reused, as in the real agent traffic.
# Everything goes to results/NAME/.
set -u
NAME=$1; MODE=${2:-full}
cd ~/hw3
OUT=results/$NAME; mkdir -p $OUT
M=~/models
TOK=$M/qwen38-fp8
MTP3='{"method":"mtp","num_speculative_tokens":3}'
LIMIT=()
COMMON=(--host 127.0.0.1 --port 8090 --served-model-name $NAME --language-model-only
        --max-num-seqs 16 --gpu-memory-utilization 0.90 --max-model-len 65536
        --default-chat-template-kwargs '{"enable_thinking": false}')

case $NAME in
  # BF16 = 50 GiB of weights, more than the GPU: 12 GB go to pinned CPU RAM. Quality reference only.
  # (The first attempt with 18 GB offload and 32k context exhausted the 30 GB of RAM and froze the
  #  machine; now 12 GB, 4k context, and the server runs in a cgroup with a hard memory limit.)
  bf16_offload)   ARGS=($M/qwen38-bf16 --cpu-offload-gb 12) ; COMMON=("${COMMON[@]/65536/4096}")
                  COMMON=("${COMMON[@]/0.90/0.92}"); LIMIT=(systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0) ;;
  fp8)            ARGS=($M/qwen38-fp8) ;;
  fp8_noprefix)   ARGS=($M/qwen38-fp8 --speculative-config "$MTP3" --no-enable-prefix-caching) ;;
  fp8_mtp3)       ARGS=($M/qwen38-fp8 --speculative-config "$MTP3") ;;
  fp8_mtp[1-9])   K=${NAME#fp8_mtp}; ARGS=($M/qwen38-fp8 --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}") ;;
  # same as fp8_mtp3 but with the FlashInfer attention backend that the FP8 KV cache forces:
  # separates the effect of the backend from the effect of the KV-cache format
  fp8_mtp3_fi)    ARGS=($M/qwen38-fp8 --speculative-config "$MTP3" --attention-backend FLASHINFER) ;;
  fp8_mtp3_kv8)   ARGS=($M/qwen38-fp8 --speculative-config "$MTP3" --kv-cache-dtype fp8) ;;
  nvfp4_mtp3)     ARGS=($M/qwen38-nvfp4 --speculative-config "$MTP3") ;;
  nvfp4_mtp3_kv8) ARGS=($M/qwen38-nvfp4 --speculative-config "$MTP3" --kv-cache-dtype fp8) ;;
  *) echo "unknown config $NAME"; exit 1 ;;
esac

# FlashInfer (needed by the FP8 KV cache) JIT-compiles kernels with nvcc + ninja. /usr/local/cuda points
# to CUDA 12.4, which cannot build for Blackwell (sm_120), so CUDA 13.0 is set explicitly; ninja comes from
# the vLLM venv; MAX_JOBS=4 caps parallel nvcc jobs (unlimited ones ran out of RAM building the FP4 GEMM).
# Only the environment of this test server changes, no packages are installed.
export MAX_JOBS=4 CUDA_HOME=/usr/local/cuda-13.0 PATH=$HOME/vllm-venv/bin:/usr/local/cuda-13.0/bin:$PATH
echo "[$NAME] start $(date +%T)"
VLLM_SERVER_DEV_MODE=1 ${LIMIT[@]+"${LIMIT[@]}"} ~/vllm-venv/bin/vllm serve "${ARGS[@]}" "${COMMON[@]}" > $OUT/serve.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8090/health >/dev/null && break
  kill -0 $PID 2>/dev/null || { echo "[$NAME] server died"; tail -30 $OUT/serve.log; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8090/health >/dev/null || { echo "[$NAME] not ready"; exit 1; }
echo "[$NAME] ready $(date +%T)"

# ---- 1. memory ------------------------------------------------------------------
{
  grep -E "GPU KV cache size|Maximum concurrency|Model loading took|model weights|Available KV cache memory" $OUT/serve.log
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
} > $OUT/memory.txt

# ---- 2. quality -----------------------------------------------------------------
if [ "$MODE" != latency ]; then
  ~/heal/.venv/bin/python kl_eval.py collect --model $NAME --out $OUT/tokens.npz > $OUT/kl.log 2>&1
  for task in "gsm8k 400" "ifeval 300"; do
    set -- $task
    ~/hw3/.venv/bin/lm_eval run --model local-chat-completions \
      --model_args model=$NAME,base_url=http://127.0.0.1:8090/v1/chat/completions,num_concurrent=16,max_retries=3,tokenizer_backend=None \
      --tasks $1 --limit $2 --apply_chat_template --fewshot_as_multiturn \
      --output_path $OUT/lm_eval > $OUT/lm_eval_$1.log 2>&1
    echo "[$NAME] $1 done $(date +%T)"
  done
fi

# ---- 3. latency / throughput ---------------------------------------------------------
if [ "$MODE" != quality ]; then
  LEVELS="1 2 4 8"
  for c in $LEVELS; do
    curl -s -X POST http://127.0.0.1:8090/reset_prefix_cache >/dev/null
    n=$(( c * 2 )); [ $n -lt 6 ] && n=6
    # benchenv = vllm-venv packages + pandas (vllm[bench]); the production venv is not modified
    ~/hw3/benchenv/bin/python -m vllm.entrypoints.cli.main bench serve --backend vllm --model $NAME --tokenizer $TOK \
      --base-url http://127.0.0.1:8090 --dataset-name custom --dataset-path data/agent_workload.jsonl \
      --skip-chat-template --custom-output-len 768 --num-prompts $n --max-concurrency $c \
      --disable-shuffle --temperature 0 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
      --save-result --save-detailed --result-dir $OUT --result-filename bench_c$c.json > $OUT/bench_c$c.log 2>&1
    echo "[$NAME] bench c=$c done $(date +%T)"
  done
  curl -s http://127.0.0.1:8090/metrics | grep -E "^vllm:(spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|prefix_cache_(queries|hits)_total)" > $OUT/metrics.txt
fi
echo "[$NAME] finished $(date +%T)"
