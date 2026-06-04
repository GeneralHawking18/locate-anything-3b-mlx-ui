# Thiết kế: Pipeline 2-Stage — YOLOE Prompt-Free + CoCa Zero-Shot ImageNet

**Ngày:** 2026-06-04
**Trạng thái:** Đã duyệt

## Mục tiêu

Xây pipeline 2 model trong `backend-2-stage/`:

1. **Stage 1 — Detect:** YOLOE-26X prompt-free (bản lớn nhất, thế hệ YOLO26) phát hiện toàn bộ vật thể trong ảnh, không cần prompt.
2. **Stage 2 — Classify:** CoCa phân loại zero-shot từng vật thể (crop từ bbox) theo 1000 class ImageNet.

Kết quả hiển thị trên Web UI React sẵn có (vẽ bbox + nhãn).

## Kiến trúc

```
Ảnh đầu vào (URL / upload base64)
        │
        ▼
Stage 1: YOLOE  (yoloe-26x-seg-pf.pt, ultralytics, chạy MPS)
        → list [bbox, yoloe_label, confidence]
        │  crop từng bbox với padding 10%
        ▼
Stage 2: CoCa   (coca_ViT-L-14 / laion2b_s13b_b90k, open_clip, chạy MPS)
        → top-3 class ImageNet + score cho mỗi crop (batch 1 lần forward)
        ▼
JSON: [{bbox, yoloe_label, confidence, imagenet_labels: [{class, score} × 3]}]
        ▼
Frontend React: toggle chế độ "LocateAnything (prompt)" / "2-Stage Auto Detect"
```

- Backend mới độc lập trong `backend-2-stage/`, chạy **port 8002** (frontend hiện gọi backend cũ ở port 8001); backend cũ giữ nguyên.
- Cấu trúc giống `backend/` hiện tại: uv + pyproject.toml + FastAPI.

## Nguồn weights

| Model | Nguồn | Cách tải | Dung lượng |
|---|---|---|---|
| YOLOE-26X-PF | Ultralytics GitHub releases | `YOLOE("yoloe-26x-seg-pf.pt")` tự tải lần đầu (cần `ultralytics` bản mới nhất) | ~120 MB |
| CoCa ViT-L-14 | HuggingFace `laion/CoCa-ViT-L-14-laion2B-s13B-b90k` | `open_clip.create_model_and_transforms("coca_ViT-L-14", pretrained="laion2b_s13b_b90k")` tự tải | ~2.5 GB |
| Tên 1000 class ImageNet + prompt templates | `open_clip.zero_shot_metadata` (có sẵn trong package) | không cần tải | — |

RAM ước tính khi chạy: ~4–5 GB unified memory.

## Thành phần code

| File | Vai trò |
|---|---|
| `backend-2-stage/detector.py` | class `YoloeDetector` (yoloe-26x-seg-pf): load model 1 lần lúc startup; `detect(image, conf) → list[Detection]` |
| `backend-2-stage/classifier.py` | class `CocaClassifier`: load model 1 lần; precompute text embeddings 1000 class ImageNet lúc startup; `classify(crops) → list[top-k labels]` — batch tất cả crop trong 1 forward pass |
| `backend-2-stage/app.py` | FastAPI: `POST /analyze` (ảnh base64 hoặc URL, query param `conf`) → detect → crop → classify → JSON; `GET /health` |
| `backend-2-stage/pyproject.toml` | deps: fastapi, uvicorn, ultralytics, open_clip_torch, torch, pillow, httpx |
| `backend-2-stage/test_pipeline.py` | chạy 1 ảnh mẫu qua cả pipeline, in kết quả — xác minh weights + MPS |
| Frontend | service gọi port 8002 + toggle chế độ, tái dùng UI vẽ bbox sẵn có |

## Data flow chi tiết

1. Nhận ảnh (base64 hoặc URL → tải về bằng httpx) → PIL Image RGB.
2. YOLOE predict với `conf` threshold (mặc định 0.25) → boxes xyxy + label gốc + confidence.
3. Crop từng box với padding 10% mỗi chiều (clamp trong biên ảnh); bỏ qua box có cạnh < 16px.
4. Preprocess các crop → stack thành batch tensor → CoCa image encoder → normalize.
5. Cosine similarity với ma trận text embeddings (precomputed, 1000 × dim) → softmax → top-3.
6. Trả JSON; bbox theo tọa độ pixel ảnh gốc.

## Xử lý lỗi & biên

- Không detect được vật thể → trả `{"detections": []}`; frontend hiện thông báo "Không tìm thấy vật thể".
- Bbox quá nhỏ (<16px cạnh) → bỏ qua, không đưa vào stage 2.
- MPS không khả dụng → fallback CPU (log warning).
- URL ảnh lỗi / base64 hỏng → HTTP 400 với thông báo rõ ràng.

## Kiểm thử

- `test_pipeline.py`: chạy end-to-end trên 1 ảnh mẫu, xác minh: weights tải được, MPS hoạt động, JSON đúng schema.
- Test thủ công qua Web UI với ảnh thật (URL + upload).

## Ngoài phạm vi (YAGNI)

- Caption tự do từ CoCa (model hỗ trợ nhưng chưa làm).
- Segmentation mask từ YOLOE (chỉ dùng bbox).
- Docker hoá (chạy native để dùng MPS, giống backend cũ).
- Custom class list ngoài ImageNet-1k.
