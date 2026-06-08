# VLM Object Detection — Full-Stack Application

Ứng dụng Web hoàn chỉnh (Full-Stack) chạy các mô hình Vision-Language **native trên Apple Silicon** (M1/M2/M3/M4, GPU Metal), gồm **2 backend service độc lập** + 1 frontend:

| Service | Mô hình | Cách dùng | Port |
|---|---|---|---|
| `backend-1-stage` | **LocateAnything-3B** (MLX) | Tìm vật thể theo **prompt** (`find: cat, dog`) | `8001` |
| `backend-2-stage` | **YOLOE-26X** + **CoCa/SigLIP** (PyTorch MPS) | **Tự động** phát hiện & phân loại mọi vật thể, không cần prompt | `8003` |
| `frontend` | React + Vite | Web UI (Glassmorphism, Dark Mode) gọi cả 2 service | `5173` |

Cả hai backend được tổ chức theo **AI Feature-based Clean Architecture** (xem [Kiến trúc](#-kiến-trúc--cấu-trúc-thư-mục)).

---

## 💻 Yêu cầu Hệ thống

- **Chip:** Apple Silicon (M1, M2, M3, M4). Bắt buộc chạy **native trên macOS** — Docker sẽ rơi về CPU và rất chậm.
- **RAM (Unified Memory):**
  - Chạy 1 service: tối thiểu `8 GB` (backend-1-stage peak ~7.8GB), khuyến nghị `16 GB`.
  - Chạy đồng thời cả 2 service: khuyến nghị `16 GB+`.
- **Công cụ:**
  ```bash
  brew install uv node aria2   # uv = quản lý Python; aria2 = tải model tốc độ cao
  ```

---

## 🚀 Cài đặt & Chạy

### 1. Backend 1-Stage — LocateAnything-3B (tìm theo prompt)

**Bước 1 — Tải model weights (~7GB, chỉ làm 1 lần):**

```bash
cd backend-1-stage
uv sync
bash scripts/download_fast.sh
```

Script dùng `aria2c` 16 luồng (nhanh gấp ~20 lần), tải về `artifacts/local_model/`.

**Bước 2 — Khởi động server:**

```bash
cd backend-1-stage
uv run uvicorn src.main:app --host 0.0.0.0 --port 8001
```

Chờ log `Model loaded.` (~30–60s lần đầu). Service dùng fork `beshkenadze/mlx-vlm@feat/locateanything-3b` (tự cài qua `uv sync`).

> ⚠️ Frontend gọi cố định port **8001** cho service này (xem `frontend/src/App.jsx`).

**API:**

```
POST /api/locate
Body: {"prompt": "find: cat", "image_url": "..."}   # hoặc "image_base64"
→ {"success": true, "raw_output": "<ref>cat</ref><box>...", 
   "objects": [{"label", "confidence", "ymin", "xmin", "ymax", "xmax"}],   # toạ độ lưới 1000x1000
   "result_image_base64": "data:image/jpeg;base64,..."}
```

- Không tìm thấy vật thể → `{"success": false, "error": "No detections found"}`
- Thiếu/hỏng ảnh → `400`

### 2. Backend 2-Stage — YOLOE + Zero-shot Classifier (tự động)

```bash
cd backend-2-stage
uv sync
uv run uvicorn src.main:app --host 0.0.0.0 --port 8003
```

Lần chạy đầu tiên sẽ:
1. Tự tải weights **YOLOE-26X prompt-free** (~165MB → `artifacts/weights/`) và **CoCa ViT-L-14** (~2.5GB từ HuggingFace).
2. Build text embeddings cho 1000 class ImageNet + 1203 class LVIS (~vài phút), cache vào `artifacts/embeddings/` — các lần sau khởi động nhanh (~15s).

Kiểm tra: `curl localhost:8003/health` → `{"status":"ok","device":"mps"}`

**API:**

```
POST /api/analyze
Body: {"image_url": "..."}            # hoặc "image_base64"
Tuỳ chọn: "conf" (0.01–0.99, mặc định 0.25)
          "top_k" (1–10, mặc định 3)
          "labels" ("imagenet" | "lvis", mặc định "imagenet")
→ {"success": true,
   "objects": [{"bbox": {x1,y1,x2,y2}, "yoloe_label", "confidence", "imagenet_labels": [{label, score}]}],
   "result_image_base64": "data:image/jpeg;base64,..."}
```

*(Tuỳ chọn)* Tải sẵn SigLIP SO400M-384 (~3.5GB, dùng cho benchmark): `bash scripts/download_siglip.sh`

### 3. Frontend (React + Vite)

```bash
cd frontend
npm install      # lần đầu
npm run dev
```

Mở 👉 **http://localhost:5173/**

- **Chế độ prompt** (cần backend-1-stage): nhập `find: <vật_thể_1>, <vật_thể_2>` — ví dụ `find: cat, hippo, dog` — rồi nhấn **Locate Object**.
- **Chế độ "2-Stage Auto Detect"** (cần backend-2-stage): chỉ cần thả ảnh, hệ thống tự phát hiện mọi vật thể.
- Ảnh đầu vào: dán URL hoặc upload file (tự chuyển Base64).

> 💡 Hai backend độc lập — chỉ cần chạy backend của chế độ bạn dùng.

---

## 🧪 Chạy test

Mỗi service có test suite riêng (pytest, không cần load model thật — model được mock qua DI):

```bash
cd backend-1-stage && uv run pytest -q     # 19 tests
cd backend-2-stage && uv run pytest -q     # 42 tests
```

Scripts kiểm tra nhanh với model thật (load model, chạy 1 ảnh mẫu):

```bash
cd backend-2-stage
uv run python scripts/check_detector.py      # chỉ stage 1 (YOLOE)
uv run python scripts/check_classifier.py    # chỉ stage 2 (CoCa)
uv run python scripts/check_pipeline.py      # end-to-end không qua HTTP

cd backend-1-stage
uv run python scripts/check_mlx.py           # smoke test MLX engine
```

---

## 📊 Benchmark (backend-2-stage)

Đánh giá 2 detector × 2 classifier trên COCO val2017 (mAP, GT-crop accuracy, latency, peak RSS):

```bash
cd backend-2-stage

# 1. Tải data COCO (idempotent, ~300 ảnh + annotations)
uv run python -m src.features.benchmark.infrastructure.download_coco

# 2. Chạy benchmark (mỗi combo 1 subprocess riêng — cô lập crash & đo RAM sạch)
uv run python -m src.features.benchmark.application.run_benchmark --num-images 5    # smoke
uv run python -m src.features.benchmark.application.run_benchmark                   # full 300 ảnh
uv run python -m src.features.benchmark.application.run_benchmark --tasks combo1 rfdetr_ref

# 3. Sinh báo cáo từ metrics
uv run python -m src.features.benchmark.presentation.report
```

Kết quả: `benchmark/results/metrics.json` + `benchmark/results/REPORT.md`.

---

## 🛠 Kiến trúc & Cấu trúc thư mục

Cả 2 backend theo **AI Feature-based Clean Architecture** — dependency luôn trỏ vào trong (`presentation → application → domain`), model AI bị cô lập trong layer `ai/`:

```text
vlm_test/
├── backend-1-stage/                  # Service MLX LocateAnything-3B
│   ├── src/
│   │   ├── main.py                   # FastAPI app + DI wiring + lifespan
│   │   ├── core/                     # config (pydantic-settings) + logging (loguru)
│   │   └── features/locate/
│   │       ├── domain/               # LocatedObject, ref_box_parser, interfaces, exceptions
│   │       ├── application/          # LocateObjectsUseCase
│   │       ├── infrastructure/       # HttpImageLoader
│   │       ├── presentation/         # controller, presenter, annotator, DI container
│   │       └── ai/providers/         # MlxVlmEngine — mọi import mlx_vlm nằm ở đây
│   ├── artifacts/local_model/        # weights ~7GB (gitignored)
│   ├── scripts/                      # download_fast.sh, check_mlx.py
│   └── tests/                        # mirror cấu trúc src/
│
├── backend-2-stage/                  # Service YOLOE + zero-shot classifier
│   ├── src/
│   │   ├── main.py
│   │   ├── core/                     # config + logging
│   │   ├── shared/utils/             # pick_device (MPS/CPU)
│   │   └── features/
│   │       ├── analyze/
│   │       │   ├── domain/           # Detection, ClassifiedObject, box_rules, interfaces
│   │       │   ├── application/      # AnalyzeImageUseCase
│   │       │   ├── infrastructure/   # HttpImageLoader
│   │       │   ├── presentation/     # controller, presenter, annotator, DI container
│   │       │   └── ai/models/        # YoloeDetector, ZeroShotClassifier (CoCa/SigLIP),
│   │       │                         #   RfDetrDetector, LlmdetDetector
│   │       └── benchmark/            # application (runner), infrastructure (COCO), presentation (report)
│   ├── artifacts/
│   │   ├── weights/                  # *.pt, siglip/ (gitignored)
│   │   ├── embeddings/               # cache text embeddings (gitignored)
│   │   └── labels/                   # coco_classes.txt, lvis_classes.txt (tracked)
│   ├── benchmark/                    # data/ (gitignored) + results/ (tracked)
│   ├── scripts/                      # check_*, download_siglip.sh
│   └── tests/                        # mirror cấu trúc src/
│
├── frontend/                         # React + Vite; UI logic ở src/App.jsx
└── docker-compose.yml                # (chưa dùng được — xem Troubleshooting)
```

Nguyên tắc chính:
- **Domain** thuần Python (dataclass + abc), không import framework/model nào.
- **Use case** là thin orchestrator nhận interface qua DI (`dependency-injector`): model nặng = `Singleton` (load 1 lần lúc startup), use case = `Factory`.
- **Đổi model** = viết adapter mới implement `IDetector`/`IClassifier`/`IVlmEngine` trong `ai/` — không file nào khác phải sửa.
- **Config tập trung** tại `src/core/config.py` (pydantic-settings, override qua `.env`).

---

## 🔧 Troubleshooting

| Vấn đề | Nguyên nhân / Cách xử lý |
|---|---|
| `localhost:8001`/`8003` trả về app lạ hoặc 404 | Một app khác (IDE, dev tool...) đang chiếm `127.0.0.1:800x`. Kiểm tra: `lsof -nP -i :8001 -i :8003`. Tắt app kia hoặc đổi port (`--port 8011` và sửa endpoint trong `frontend/src/App.jsx`). (2-stage từng dùng `8002` nhưng bị Antigravity IDE chiếm nên đã chuyển sang `8003`.) |
| Lần đầu khởi động 2-stage rất lâu | Đang build text embeddings (~vài phút) — chỉ xảy ra 1 lần, sau đó cache ở `artifacts/embeddings/`. |
| `download_fast.sh` lỗi `huggingface-cli not found` | Chạy `uv sync` trong `backend-1-stage` trước khi chạy script. |
| Docker compose không build được | `backend-1-stage` chưa có Dockerfile, và Docker không dùng được GPU Metal — hãy chạy native theo hướng dẫn trên. |
| Hết RAM khi chạy cả 2 backend | Tắt service không dùng, hoặc chạy lần lượt. |
