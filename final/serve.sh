#!/bin/bash
# Live server for the defence demo. Same agent flags as production (~/agent/start-vllm-fp8.sh):
# tool-call parser qwen3_coder, reasoning parser, 64k context.
#
#   ./serve.sh prod     FP8 + MTP3                         (what runs in production now)
#   ./serve.sh final    NVFP4 + MTP3 + FlashInfer + FP8 KV (result of HW3)
#   ./serve.sh base     FP8 without acceleration           (HW3 starting point, for "before/after")
#   ./serve.sh ds-fp8   DeepSeek-R1-Distill-Qwen-32B, FP8  (bonus: a distilled model)
#   ./serve.sh ds-awq   DeepSeek-R1-Distill-Qwen-32B, AWQ 4-bit
#   ./serve.sh ds-fp8-ngram DeepSeek FP8 + n-gram (prompt lookup) speculation, no draft model
#   ./serve.sh ds-fp8-spec  DeepSeek FP8 + draft DeepSeek-R1-Distill-1.5B (fails in vLLM 0.34: vocab sizes 152064 vs 151936)
#
# PORT=8090 by default, so it never collides with production on 8082. The production
# service must be stopped first (both need the whole GPU):  systemctl --user stop vllm-fp8
# and started again afterwards:                              systemctl --user start vllm-fp8
set -eu
MODE=${1:-final}; PORT=${PORT:-8090}; M=~/models
MTP3='{"method":"mtp","num_speculative_tokens":3}'
AGENT=(--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
       --limit-mm-per-prompt '{"image":0,"video":0}')
case $MODE in
  base)   ARGS=($M/qwen38-fp8 "${AGENT[@]}") ;;
  prod)   ARGS=($M/qwen38-fp8 "${AGENT[@]}" --speculative-config "$MTP3") ;;
  final)  ARGS=($M/qwen38-nvfp4 "${AGENT[@]}" --speculative-config "$MTP3" --kv-cache-dtype fp8) ;;
  # DeepSeek-R1-Distill-Qwen-32B is a plain transformer: 256 KiB of KV cache per token (Qwen3.8 hybrid: ~64),
  # so 64k context does not fit next to 33 GB of FP8 weights; shorter context for it
  ds-fp8) ARGS=($M/ds32-fp8 --reasoning-parser deepseek_r1); LEN=${LEN:-16384} ;;
  ds-awq) ARGS=($M/ds32-awq --reasoning-parser deepseek_r1); LEN=${LEN:-32768} ;;
  # speculative decoding with a distilled draft: DeepSeek-R1-Distill-Qwen-1.5B (same tokenizer) guesses K tokens
  # draft-free speculation: guess the next tokens from n-gram matches in the prompt (prompt lookup)
  ds-fp8-ngram) ARGS=($M/ds32-fp8 --reasoning-parser deepseek_r1
                      --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}'); LEN=${LEN:-16384} ;;
  ds-fp8-spec) ARGS=($M/ds32-fp8 --reasoning-parser deepseek_r1
                     --speculative-config "{\"model\":\"$M/ds1p5b\",\"num_speculative_tokens\":${K:-4}}"); LEN=${LEN:-16384} ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
# FlashInfer (FP8 KV cache) JIT-builds kernels: needs CUDA 13 for Blackwell and capped parallel jobs
export MAX_JOBS=4 CUDA_HOME=/usr/local/cuda-13.0 PATH=$HOME/vllm-venv/bin:/usr/local/cuda-13.0/bin:$PATH
exec ~/vllm-venv/bin/vllm serve "${ARGS[@]}" --served-model-name "$MODE" --host 127.0.0.1 --port "$PORT" \
  --max-model-len "${LEN:-65536}" --max-num-seqs 16 --gpu-memory-utilization 0.88
