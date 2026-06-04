# MLX Inference Migration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tạo backend mới `backend-mlx/` chạy inference với `mlx-community/LocateAnything-3B-8bit` qua MLX-VLM — giữ nguyên `backend/` (PyTorch) để so sánh.

**Architecture:** `backend-mlx/` là một FastAPI project độc lập, dùng `mlx_vlm.load()` + `mlx_vlm.generate()` từ feature branch của beshkenadze/mlx-vlm. Model được download về `backend-mlx/local_model/` bằng aria2c (16 threads) để tăng tốc. API contract giống hệt `backend/` (`POST /api/locate`, port 8001) nên frontend không cần thay đổi.

**Tech Stack:** FastAPI, MLX-VLM (git feature branch `feat/locateanything-3b`), MLX (Apple Silicon Metal GPU), OpenCV, Pillow, uv, aria2c

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| ✅ Done | `backend-mlx/pyproject.toml` | Project metadata + mlx-vlm deps |
| ✅ Done | `backend-mlx/.python-version` | Pin Python 3.12 |
| Create | `backend-mlx/download_fast.sh` | Download model với aria2c 16 threads |
| Create | `backend-mlx/test_mlx.py` | Smoke test load từ local_model/ |
| Create | `backend-mlx/app.py` | FastAPI app load từ local_model/ |

> `backend/` **không bị thay đổi.**

---

### ~~Task 1: Khởi tạo project backend-mlx~~ ✅ DONE

---

### Task 2: Tạo download_fast.sh và download model

**Files:**
- Create: `backend-mlx/download_fast.sh`

Model `mlx-community/LocateAnything-3B-8bit` có 1 file lớn (`model.safetensors` 4.14 GB) và nhiều file nhỏ. Dùng aria2c cho file lớn, huggingface-cli cho phần còn lại.

- [ ] **Step 1: Tạo backend-mlx/download_fast.sh**

  ```bash
  #!/bin/bash
  set -e

  mkdir -p local_model

  echo "Downloading model.safetensors (4.14 GB) with aria2c (16 threads)..."
  /opt/homebrew/bin/aria2c -x 16 -s 16 -k 1M --continue=true \
    -d local_model \
    -o model.safetensors \
    "https://huggingface.co/mlx-community/LocateAnything-3B-8bit/resolve/main/model.safetensors"

  echo "Downloading remaining config files via huggingface-cli..."
  .venv/bin/huggingface-cli download mlx-community/LocateAnything-3B-8bit \
    --local-dir local_model \
    --ignore-patterns "*.safetensors"

  echo "Download Complete!"
  ```

- [ ] **Step 2: Cấp quyền execute và chạy**

  ```bash
  cd backend-mlx
  chmod +x download_fast.sh
  bash download_fast.sh
  ```

  Chạy từ `backend-mlx/` để `.venv/bin/huggingface-cli` resolve đúng.
  Đợi cho đến khi thấy `Download Complete!`.

- [ ] **Step 3: Verify file tồn tại**

  ```bash
  ls -lh backend-mlx/local_model/model.safetensors
  ls backend-mlx/local_model/config.json
  ```

  Expected:
  ```
  -rw-r--r--  1 ...  4.1G  ... model.safetensors
  backend-mlx/local_model/config.json
  ```

---

### Task 3: Viết MLX smoke test (load từ local_model/)

**Files:**
- Create: `backend-mlx/test_mlx.py`

- [ ] **Step 1: Tạo backend-mlx/test_mlx.py**

  ```python
  """Standalone smoke test: loads MLX model from local_model/ and runs one inference."""
  from mlx_vlm import load, generate
  from mlx_vlm.prompt_utils import apply_chat_template
  from mlx_vlm.utils import load_config

  MODEL_PATH = "./local_model"
  TEST_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
  TEST_PROMPT = "Locate all the instances that matches the following description: cat."

  print("Loading model from local_model/...")
  model, processor = load(MODEL_PATH)
  config = load_config(MODEL_PATH)
  print("Model loaded.")

  formatted_prompt = apply_chat_template(
      processor, config, TEST_PROMPT, num_images=1
  )

  print("Running inference...")
  output = generate(
      model,
      processor,
      formatted_prompt,
      [TEST_IMAGE_URL],
      max_tokens=512,
      temp=0.0,
  )

  print("Raw output:", output)
  assert "<box>" in output, f"Expected <box> token in output, got: {output}"
  print("PASS: bounding box token found in output.")
  ```

- [ ] **Step 2: Chạy smoke test**

  ```bash
  cd backend-mlx
  source .venv/bin/activate
  python test_mlx.py
  ```

  Expected:
  ```
  Loading model from local_model/...
  Model loaded.
  Running inference...
  Raw output: <ref>cat</ref><box><135><280><450><570></box>
  PASS: bounding box token found in output.
  ```

  Nếu `AssertionError`: model chạy nhưng không có `<box>` — check lại format prompt.

---

### Task 4: Viết app.py FastAPI (load từ local_model/)

**Files:**
- Create: `backend-mlx/app.py`

- [ ] **Step 1: Tạo backend-mlx/app.py**

  ```python
  import io
  import base64
  import re
  import asyncio
  from functools import partial
  from contextlib import asynccontextmanager

  import cv2
  import numpy as np
  import requests
  from fastapi import FastAPI, HTTPException
  from fastapi.middleware.cors import CORSMiddleware
  from pydantic import BaseModel
  from PIL import Image

  from mlx_vlm import load, generate
  from mlx_vlm.prompt_utils import apply_chat_template
  from mlx_vlm.utils import load_config

  MODEL_PATH = "./local_model"

  model = None
  processor = None
  config = None


  @asynccontextmanager
  async def lifespan(app: FastAPI):
      global model, processor, config
      print(f"Loading model from {MODEL_PATH} via MLX...")
      model, processor = load(MODEL_PATH)
      config = load_config(MODEL_PATH)
      print("Model loaded.")
      yield
      print("Shutting down.")


  app = FastAPI(lifespan=lifespan)

  app.add_middleware(
      CORSMiddleware,
      allow_origins=["*"],
      allow_credentials=True,
      allow_methods=["*"],
      allow_headers=["*"],
  )


  class LocateRequest(BaseModel):
      prompt: str
      image_url: str = None
      image_base64: str = None


  def _draw_bounding_box(image: Image.Image, ymin, xmin, ymax, xmax) -> str:
      img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
      img_height, img_width, _ = img_cv.shape

      x1 = int(xmin * img_width / 1000)
      y1 = int(ymin * img_height / 1000)
      x2 = int(xmax * img_width / 1000)
      y2 = int(ymax * img_height / 1000)

      cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 3)

      _, buffer = cv2.imencode(".jpg", img_cv)
      return base64.b64encode(buffer).decode("utf-8")


  def _run_inference(pil_image: Image.Image, prompt: str) -> str:
      """Synchronous MLX inference — runs in thread pool to avoid blocking the event loop."""
      formatted_prompt = apply_chat_template(
          processor, config, prompt, num_images=1
      )
      return generate(
          model,
          processor,
          formatted_prompt,
          [pil_image],
          max_tokens=512,
          temp=0.0,
      )


  @app.post("/api/locate")
  async def locate_object(req: LocateRequest):
      if not req.image_url and not req.image_base64:
          raise HTTPException(status_code=400, detail="Provide image_url or image_base64")

      try:
          if req.image_url:
              response = requests.get(req.image_url, timeout=15)
              response.raise_for_status()
              image = Image.open(io.BytesIO(response.content)).convert("RGB")
          else:
              b64_data = req.image_base64
              if "," in b64_data:
                  b64_data = b64_data.split(",")[1]
              image = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")

          loop = asyncio.get_event_loop()
          output_text = await loop.run_in_executor(
              None, partial(_run_inference, image, req.prompt)
          )

          pattern = r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>"
          match = re.search(pattern, output_text)

          if match:
              ymin, xmin, ymax, xmax = [int(g) for g in match.groups()]
              result_b64 = _draw_bounding_box(image, ymin, xmin, ymax, xmax)
              return {
                  "success": True,
                  "raw_output": output_text,
                  "box": {"ymin": ymin, "xmin": xmin, "ymax": ymax, "xmax": xmax},
                  "result_image_base64": f"data:image/jpeg;base64,{result_b64}",
              }
          else:
              return {"success": False, "raw_output": output_text, "error": "No bounding box found"}

      except Exception as e:
          raise HTTPException(status_code=500, detail=str(e))
  ```

- [ ] **Step 2: Verify syntax**

  ```bash
  cd backend-mlx
  source .venv/bin/activate
  python -c "import ast; ast.parse(open('app.py').read()); print('Syntax OK')"
  ```

  Expected: `Syntax OK`

---

### Task 5: Integration test

- [ ] **Step 1: Start server trên port 8001**

  ```bash
  cd backend-mlx
  source .venv/bin/activate
  uvicorn app:app --host 0.0.0.0 --port 8001
  ```

  Đợi đến khi thấy `Model loaded.`

- [ ] **Step 2: Gửi test request**

  ```bash
  curl -s -X POST http://localhost:8001/api/locate \
    -H "Content-Type: application/json" \
    -d '{
      "prompt": "Locate all the instances that matches the following description: cat.",
      "image_url": "http://images.cocodataset.org/val2017/000000039769.jpg"
    }' | python -m json.tool
  ```

  Expected: `"success": true` với `"box"` coordinates.

---

## Cấu trúc cuối cùng

```
vlm_test/
├── backend/            ← PyTorch (giữ nguyên, port 8000)
├── backend-mlx/        ← MLX-VLM (port 8001)
│   ├── .python-version
│   ├── pyproject.toml
│   ├── download_fast.sh
│   ├── local_model/    ← model files tải về
│   ├── test_mlx.py
│   └── app.py
├── frontend/           ← đã trỏ sang port 8001
└── docker-compose.yml
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `aria2c: command not found` | aria2 chưa cài | `brew install aria2` |
| `huggingface-cli: command not found` | Chạy script từ sai thư mục | Chạy từ bên trong `backend-mlx/` (để `.venv/bin` đúng đường dẫn) |
| `ModuleNotFoundError: mlx_vlm` | `.venv` chưa activate | `source .venv/bin/activate` |
| `"success": false` không có `<box>` | Prompt format sai | Dùng prefix: `Locate all the instances that matches the following description: <object>.` |
| Inference rất chậm | MLX không dùng GPU | Kiểm tra macOS ≥ 13.3, chạy native (không qua Docker) |
