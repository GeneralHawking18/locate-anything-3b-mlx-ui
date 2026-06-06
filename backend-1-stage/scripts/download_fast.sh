#!/bin/bash
set -e

# Kiểm tra xem aria2 đã được cài đặt chưa
if ! command -v aria2c &> /dev/null; then
    echo "Lỗi: aria2c chưa được cài đặt."
    echo "Vui lòng chạy lệnh: brew install aria2"
    exit 1
fi

# luôn chạy từ root backend-1-stage bất kể cwd
cd "$(dirname "$0")/.."

mkdir -p artifacts/local_model

echo "Bắt đầu tải các file safetensors lớn bằng aria2c (tốc độ cao)..."

# Tải file safetensors 1
aria2c -x 16 -s 16 -k 1M --continue=true \
  -d artifacts/local_model \
  -o model-00001-of-00002.safetensors \
  "https://huggingface.co/andai-labs/LocateAnything-3B-MLX/resolve/main/model-00001-of-00002.safetensors"

# Tải file safetensors 2
aria2c -x 16 -s 16 -k 1M --continue=true \
  -d artifacts/local_model \
  -o model-00002-of-00002.safetensors \
  "https://huggingface.co/andai-labs/LocateAnything-3B-MLX/resolve/main/model-00002-of-00002.safetensors"

echo "Bắt đầu tải các file cấu hình (config/tokenizer)..."
# Tải các file cấu hình còn lại thông qua huggingface-cli
.venv/bin/huggingface-cli download andai-labs/LocateAnything-3B-MLX \
  --local-dir artifacts/local_model \
  --ignore-patterns "*.safetensors"

echo "Hoàn tất việc tải mô hình!"
