#!/usr/bin/env bash
set -euo pipefail

# Parameterized vLLM OpenAI-compatible server launcher for single-GPU (e.g., Colab T4 16GB).
# Usage:
#   MODEL=Qwen/Qwen2.5-3B-Instruct MODE=fp16 ./src/serve_vllm.sh
#   MODEL=Qwen/Qwen2.5-3B-Instruct-AWQ MODE=awq CHUNKED_PREFILL=1 ./src/serve_vllm.sh

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MODE="${MODE:-fp16}"                 # fp16 | awq | gptq
CHUNKED_PREFILL="${CHUNKED_PREFILL:-0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

EXTRA_ARGS=()
# Note: Turing (T4) does not natively support BF16; FP16 is used by default.
DTYPE="float16"

if [[ "$MODE" == "awq" ]]; then
  EXTRA_ARGS+=(--quantization awq)
elif [[ "$MODE" == "gptq" ]]; then
  EXTRA_ARGS+=(--quantization gptq)
fi

if [[ "$CHUNKED_PREFILL" == "1" ]]; then
  EXTRA_ARGS+=(--enable-chunked-prefill)
fi

echo "Starting vLLM server: model=$MODEL mode=$MODE dtype=$DTYPE port=$PORT chunked_prefill=$CHUNKED_PREFILL"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --dtype "$DTYPE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --port "$PORT" \
  "${EXTRA_ARGS[@]}"
