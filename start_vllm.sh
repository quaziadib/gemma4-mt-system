#!/usr/bin/env bash
# Starts the VLLM OpenAI-compatible server for Gemma 4 26B A4B (GGUF)
set -euo pipefail

GGUF_MODEL="unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_XL"
# Gemma 4 uses the Gemma 3 tokenizer (same family)
TOKENIZER="google/gemma-3-27b-it"

# Tune these to your hardware.
# Q4_K_XL weights ~15 GB on a single RTX 4090 (24 GB).
# 0.85 leaves ~3.6 GB for KV-cache + CUDA overhead.
# If you get OOM, lower MAX_MODEL_LEN first (e.g. 2048).
GPU_MEMORY_UTIL="${GPU_MEMORY_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"

echo "Starting VLLM server — model: ${GGUF_MODEL}"
echo "  GPU memory util : ${GPU_MEMORY_UTIL}"
echo "  Max model len   : ${MAX_MODEL_LEN}"
echo "  Tensor parallel : ${TENSOR_PARALLEL}"
echo "  Listen          : ${HOST}:${PORT}"

vllm serve "${GGUF_MODEL}" \
    --tokenizer "${TOKENIZER}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTIL}" \
    --tensor-parallel-size "${TENSOR_PARALLEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --served-model-name "unsloth/gemma-4-26B-A4B-it-GGUF" \
    --enable-prefix-caching \
    --trust-remote-code
