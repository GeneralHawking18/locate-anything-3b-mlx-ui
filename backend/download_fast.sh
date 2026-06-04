#!/bin/bash
set -e

mkdir -p local_model

# One aria2c call per large safetensors file (16 parallel streams per file)
/opt/homebrew/bin/aria2c -x 16 -s 16 -k 1M --continue=true \
  -d local_model \
  -o model.safetensors \
  "https://huggingface.co/mlx-community/SomeVLM-3B-8bit/resolve/main/model.safetensors"

# All config/tokenizer files (skip already-downloaded safetensors)
.venv/bin/huggingface-cli download mlx-community/SomeVLM-3B-8bit \
  --local-dir local_model \
  --ignore-patterns "*.safetensors"

echo "Download Complete!"
