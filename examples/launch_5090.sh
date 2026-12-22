#!/usr/bin/env bash
# Qwen4-35B-A3B-NVFP4 on a single RTX 5090 32GB (TP1), same fork features.
# NOTE: this 5090 configuration is provided for the same SM120 code path but
# was NOT benchmarked on a 5090 by the author. Start at 256K and raise
# CONTEXT_LENGTH / MAX_TOTAL_TOKENS after checking available_gpu_mem.
#
# Override via environment:
#   MODEL_PATH=/path/to/Qwen4-35B-A3B-NVFP4
#   PORT=8080
#   CONTEXT_LENGTH=262144
#   MAX_TOTAL_TOKENS=262144
#   API_KEY=...            (optional)
#   HICACHE_SIZE=32
#   G40_VISION_INT4=0      (optional: keep vision tower in bf16 on 32GB)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-radix}"
PORT="${PORT:-8080}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}"
HICACHE_SIZE="${HICACHE_SIZE:-32}"

export SGLANG_VLM_CACHE_SIZE_MB="${SGLANG_VLM_CACHE_SIZE_MB:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

API_ARGS=()
if [ -n "${API_KEY:-}" ]; then
  API_ARGS=(--api-key "${API_KEY}")
fi

cd "$(dirname "$0")/.."

exec python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tp-size 1 --host 0.0.0.0 --port "${PORT}" "${API_ARGS[@]}" \
  --trust-remote-code \
  --context-length "${CONTEXT_LENGTH}" \
  --chunked-prefill-size 512 --max-prefill-tokens 4096 --page-size 64 \
  --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 5 --mamba-full-memory-ratio 0.95 \
  --max-running-requests 1 \
  --mem-fraction-static 0.98 --max-total-tokens "${MAX_TOTAL_TOKENS}" \
  --kv-cache-dtype fp4_e4m3_block16 --qsa-indexer-dtype fp8_e4m3 \
  --disable-prefill-cuda-graph --sleep-on-idle \
  --image-processor-backend pil \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --enable-metrics --watchdog-timeout 1200 --cuda-graph-max-bs-decode 1 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 2 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 2 \
  --speculative-draft-model-quantization nvfp4_online \
  --enable-hierarchical-cache --hicache-size "${HICACHE_SIZE}" \
  --hicache-host-memory-mode cache --hicache-write-policy write_back \
  --hicache-io-backend direct --hicache-mem-layout page_first
