#!/usr/bin/env bash
set -euo pipefail
model_dir="${QUANT_MODEL_DIR:-/opt/models/Qwen3.8-27B}"
tp_size="${QUANT_TP_SIZE:-1}"
vllm serve "$model_dir" \
  --served-model-name qwen38-27b \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size "$tp_size" \
  --dtype bfloat16 \
  --max-model-len 65536 \
  --max-num-seqs 4 \
  --enable-prefix-caching \
  --reasoning-parser qwen3
