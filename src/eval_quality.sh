#!/usr/bin/env bash
set -euo pipefail

# Wrapper for lm-evaluation-harness (hellaswag + gsm8k)
# Usage:
#   MODEL=Qwen/Qwen2.5-3B-Instruct LIMIT=100 ./src/eval_quality.sh

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LIMIT="${LIMIT:-100}"
OUT_DIR="${OUT_DIR:-results/eval_scores}"
TASKS="${TASKS:-hellaswag,gsm8k}"

mkdir -p "$OUT_DIR"

echo "Running lm_eval on $MODEL (tasks=$TASKS, limit=$LIMIT)..."
lm_eval \
  --model hf \
  --model_args "pretrained=${MODEL},dtype=float16" \
  --tasks "$TASKS" \
  --limit "$LIMIT" \
  --batch_size auto \
  --output_path "$OUT_DIR"
