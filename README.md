# LocateAnything-3B-MLX: Full-Stack Application

Đây là một ứng dụng Web hoàn chỉnh (Full-Stack) được thiết kế đặc biệt để chạy mô hình AI **LocateAnything-3B** tối ưu hóa cho vi xử lý Apple Silicon (Mac M1/M2/M3/M4) bằng sức mạnh của GPU.

Ứng dụng cho phép bạn tìm kiếm và khoanh vùng bất cứ vật thể nào trong một bức ảnh chỉ bằng một câu lệnh (prompt) đơn giản.

## 🌟 Tính năng nổi bật
- **Nhận diện chính xác**: Sử dụng mô hình Vision-Language mạnh mẽ của NVIDIA (được tối ưu hóa chạy trực tiếp qua MLX Framework).
- **Trải nghiệm tốc độ cao**: Xử lý hình ảnh trực tiếp trên Mac's GPU (Unified Memory) cho thời gian trễ cực thấp.
- **Giao diện hiện đại**: Web UI được thiết kế bằng React/Vite với CSS thuần mang phong cách Glassmorphism (Kính mờ) và Dark Mode.
- **Hỗ trợ Đa nguồn ảnh**: Dán URL ảnh trực tiếp từ internet hoặc Upload file ảnh từ máy tính (tự động chuyển sang Base64).

---

## 💻 Yêu cầu Hệ thống (System Requirements)

Mô hình có kích thước khá lớn nên bạn cần đảm bảo cấu hình tối thiểu:
- **Chip xử lý:** Apple Silicon (M1, M2, M3, M4 series).
- **RAM (Unified Memory):**
  - **Tối thiểu:** `8 GB` (Lưu ý: Mô hình có mức cấp phát bộ nhớ đỉnh điểm (Peak Footprint) lên tới ~7.82 GB, nên máy 8GB sẽ phải sử dụng Swap và có thể hơi chậm).
  - **Khuyến nghị:** `16 GB` trở lên để có trải nghiệm mượt mà.
- **RAM Vật lý bị chiếm dụng thực tế khi chạy (Resident):** ~4.29 GB.

---

## 🚀 Hướng dẫn Cài đặt & Chạy (Native trên Mac)

Để mô hình có thể tận dụng tối đa sức mạnh của card đồ họa **GPU Metal**, hệ thống phải được chạy **Native (Trực tiếp)** trên macOS (Việc chạy qua Docker sẽ khiến hệ thống phải dùng CPU và rất chậm).

### Bước 1: Tải Trọng số Mô hình (Model Weights)

(Bắt buộc làm 1 lần duy nhất). Hệ thống cung cấp sẵn script sử dụng `aria2` để tải ~7GB trọng số mô hình với tốc độ cao (nhanh gấp 20 lần bình thường).

1. Cài đặt `aria2` (nếu máy bạn chưa có) bằng lệnh:
   ```bash
   brew install aria2
   ```
2. Mở Terminal và đi vào thư mục dự án.
3. Chạy script tải tốc độ cao:
   ```bash
   cd backend-1-stage
   uv sync
   bash scripts/download_fast.sh
   ```
   *(Script sẽ tải toàn bộ mô hình vào thư mục `artifacts/local_model/`)*

### Bước 2: Khởi động Backend (FastAPI + MLX)

Phiên bản này sử dụng thư viện `mlx-vlm` đặc chế (sử dụng nhánh fork `beshkenadze/mlx-vlm@feat/locateanything-3b` từ cộng đồng để hỗ trợ kiến trúc mô hình mới).

```bash
cd backend-1-stage
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

(hoặc kích hoạt venv trước: `source .venv/bin/activate` rồi chạy `uvicorn src.main:app --host 0.0.0.0 --port 8000`)

### Bước 3: Khởi động Frontend (React + Vite)

Frontend là giao diện website trực quan cho người dùng.

1. Mở cửa sổ Terminal tiếp theo.
2. Di chuyển vào thư mục frontend:
   ```bash
   cd frontend
   ```
3. Khởi động môi trường phát triển (dev server):
   ```bash
   npm run dev
   ```

### Bước 4: Trải nghiệm Ứng dụng
- Sau khi cả Terminal Backend và Frontend đều đã chạy thành công, hãy mở trình duyệt web và truy cập vào: 👉 **[http://localhost:5173/](http://localhost:5173/)**
- Giao diện Web sẽ xuất hiện. Bạn có thể kéo thả hoặc dán URL một bức ảnh vào màn hình. Ở ô **Target Object Prompt**, hãy nhập theo cú pháp: `find: <tên_vật_thể>` (hoặc tìm nhiều vật thể cùng lúc: `find: <vật_thể_1>, <vật_thể_2>...`). Ví dụ: `find: cat, hippo, dog`. Lưu ý chữ `find:` và danh sách vật thể được phân cách bởi một dấu cách, rồi nhấn nút **Locate Object**.

---

## 🔬 Backend 2-Stage (YOLOE-26X + CoCa) — Tự động phát hiện mọi vật thể

Pipeline 2 model không cần prompt: **YOLOE-26X prompt-free** phát hiện toàn bộ vật thể, sau đó **CoCa ViT-L-14** (LAION, qua `open_clip`) phân loại từng vật thể theo 1000 class ImageNet. Cả hai chạy trên GPU Metal (MPS).

### Chạy backend 2-stage

```bash
cd backend-2-stage
uv sync
uv run uvicorn src.main:app --host 0.0.0.0 --port 8002
```

Lần chạy đầu tiên sẽ:
1. Tự tải weights YOLOE (`artifacts/weights/yoloe-26x-seg-pf.pt`, ~165MB) và CoCa (~2.5GB từ HuggingFace).
2. Build text embeddings cho 1000 class ImageNet (~vài phút), cache vào `artifacts/embeddings/imagenet_text_embeddings.pt` — các lần sau khởi động nhanh.

### API

`POST /api/analyze` — body: `{"image_url": "..."}` hoặc `{"image_base64": "..."}`, tùy chọn `"conf"` (mặc định 0.25) và `"top_k"` (mặc định 3).

Trên Web UI, chọn chế độ **"2-Stage Auto Detect"**.

---

## 🛠 Cấu trúc thư mục

- `/backend-1-stage`: Service MLX LocateAnything-3B theo AI Clean Architecture:
  - `src/core/` — config + logging
  - `src/features/locate/` — domain / application / infrastructure / presentation / ai
  - `artifacts/local_model/` — model weights (~7GB, gitignored)
  - `scripts/` — download_fast.sh, check_mlx.py
- `/frontend`: Chứa mã nguồn React. UI logic nằm trong `src/App.jsx` và CSS nằm trong `src/index.css`.
- `docker-compose.yml`: Cấu hình Docker liên kết cả 2 service.
- `/backend-2-stage`: Service 2-stage theo AI Clean Architecture:
  - `src/core/` — config (pydantic-settings) + logging (loguru)
  - `src/features/analyze/` — domain / application / infrastructure / presentation / ai
  - `src/features/benchmark/` — benchmark COCO offline
  - `artifacts/` — model weights, embeddings cache, label files
  - `scripts/` — check_detector, check_classifier, check_pipeline, download_siglip
