#!/bin/bash
# Tải sẵn weights SigLIP SO400M-384 (~3.5GB) bằng aria2c 16 luồng song song
# (nhanh hơn 5-20x so với hub tải on-demand). Tuỳ chọn: nếu không chạy script
# này, classifier tự fallback tải từ HuggingFace hub (resolve_pretrained).
set -e
cd "$(dirname "$0")/.."   # -> backend-2-stage/

command -v aria2c >/dev/null || {
  echo "aria2c chưa cài: brew install aria2 (hoặc bỏ qua — hub sẽ tự tải)"
  exit 1
}

mkdir -p artifacts/weights/siglip
aria2c -x 16 -s 16 -k 1M --continue=true \
  -d artifacts/weights/siglip -o open_clip_model.safetensors \
  "https://huggingface.co/timm/ViT-SO400M-14-SigLIP-384/resolve/main/open_clip_model.safetensors"

echo "SigLIP weights ready: artifacts/weights/siglip/open_clip_model.safetensors"
