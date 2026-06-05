# LLMDet-L Detector Adapter — Design Spec

**Ngày:** 2026-06-05
**Phạm vi:** CHỈ adapter + smoke test bằng mắt. KHÔNG sửa benchmark, KHÔNG sửa app, KHÔNG thêm dependency.

## Mục tiêu

Tạo adapter `LlmdetDetector` cho model LLMDet-Large (open-vocabulary detector, LVIS-minival AP 56.6 — gần gấp đôi YOLOE prompt-free 27.2) với cùng interface `detect()` như `YoloeDetector`/`RfDetrDetector`, để:

1. Xác nhận LLMDet chạy được trên Apple Silicon (MPS) — đo tốc độ thật (giây/ảnh).
2. Kiểm tra bằng mắt trên 2 ảnh `data/`: có bắt được vật ngoài 80 class COCO không (cá sấu/cua/lạc đà — nơi RF-DETR mù) và box ở cảnh đông có tốt hơn YOLOE không.
3. Tạo nền cho quyết định sau: có đáng cắm vào benchmark COCO/LVIS làm detector stage-1 mới không.

## Bối cảnh

- Chẩn đoán trên COCO val (300 ảnh) cho thấy YOLOE-26X prompt-free là điểm yếu về box trong không gian COCO (class-agnostic AP 0.32, sót 34% GT) so với RF-DETR (0.51) — nhưng RF-DETR closed-set 80 class, không thay được vai trò "detect anything".
- Nghiên cứu (2026-06-05) chốt LLMDet là ứng viên local tốt nhất: weights mở `iSEE-Laboratory/llmdet_large` (0.3B params, Apache-2.0), chạy qua HuggingFace `transformers` (kiến trúc MM-Grounding-DINO, đã có trong transformers 5.10.2 — **đã verify trong môi trường dự án**), có đường pure-PyTorch (`disable_custom_kernels`) nên khả thi trên MPS.

## Facts đã xác minh

- `transformers==5.10.2` (đã cài) có `MMGroundingDinoForObjectDetection`; checkpoint load qua `AutoModelForZeroShotObjectDetection` + `AutoProcessor`.
- API: `processor(images=..., text=[[list tên class]], return_tensors="pt")` → `model(**inputs)` → `processor.post_process_grounded_object_detection(outputs, threshold=..., target_sizes=[(h, w)])` trả scores/boxes (xyxy pixel)/text_labels.
- Giới hạn prompt: họ Grounding-DINO encode text bằng BERT, `max_text_len = 256 token` → 1203 tên LVIS (~3000+ token) KHÔNG nhét vừa một lượt; phải chia chunk. Chunked evaluation chính là protocol các tác giả dùng để đo số LVIS công bố.
- Score của Grounding-DINO là **sigmoid độc lập từng class** (không phải softmax cạnh tranh) → chia chunk rồi gộp gần như tương đương về ngữ nghĩa với chạy một lượt; sai lệch nhỏ còn lại do BERT encode cả chuỗi (class chịu ảnh hưởng nhẹ từ hàng xóm trong chunk) — chấp nhận, khắc phục bằng chunk thứ tự cố định để tái lập được.
- `lvis_classes.txt` (1203 dòng) đã có sẵn ở `backend-2-stage/`.

## Thiết kế

### 1. File mới: `backend-2-stage/benchmark/detector_llmdet.py`

Cùng khuôn với `benchmark/detector_rfdetr.py`:

```
LlmdetDetector(device: str | None = None)
  - MODEL_ID = "iSEE-Laboratory/llmdet_large"
  - device mặc định qua detector.pick_device() (mps/cpu)
  - load AutoProcessor + AutoModelForZeroShotObjectDetection, .eval()
  - đọc lvis_classes.txt → VOCAB (1203 tên, thứ tự file)
  - build chunks một lần ở __init__: đóng gói tham lam theo thứ tự,
    mỗi chunk ≤ 256 token (đo bằng chính tokenizer của processor,
    tính cả separator); assert không sót class nào
  - fell_back_to_cpu: bool — fallback MPS→CPU một lần khi gặp
    (NotImplementedError, RuntimeError), log nguyên nhân thật,
    re-raise nếu đã ở CPU (y hệt RfDetrDetector)

detect(image: PIL.Image, conf: float = 0.25) -> list[Detection]
  - với từng chunk: forward + post_process_grounded_object_detection(
      threshold=conf, target_sizes=[(h, w)])
  - gom tất cả (label=tên LVIS khớp, score, box xyxy int) từ mọi chunk
  - NMS class-agnostic IoU 0.7 xuyên chunk (giữ box score cao nhất) —
    khử trường hợp một vật bị nhiều chunk bắt với tên khác nhau
  - trả list[Detection] (dataclass sẵn có của detector.py)
```

Ghi chú NMS: vật lồng nhau khác cỡ (cà vạt trong người) có IoU thấp nên không bị đè oan; chỉ box cùng cỡ chồng >70% bị gộp — hầu hết là trùng thật. Ngưỡng 0.7 đặt làm hằng số module để chỉnh được nếu smoke cho thấy mất vật.

### 2. Test thuần logic: `backend-2-stage/tests/test_llmdet_chunking.py`

Không load model, không cần mạng: hàm chunking nhận một callable đếm token, test dùng fake tokenizer đơn giản (đếm từ) — logic đóng gói không phụ thuộc tokenizer cụ thể:

- Chunking: mọi chunk ≤ giới hạn token; hợp của các chunk = đúng 1203 class, không trùng, không sót; thứ tự ổn định.
- NMS: 2 box IoU > 0.7 → giữ 1 cái score cao hơn; 2 box IoU < 0.7 → giữ cả hai; box lồng nhau khác cỡ (IoU thấp) → giữ cả hai.

Hàm chunking + NMS viết dạng hàm thuần (module-level) để test không cần model.

### 3. Smoke test bằng mắt (không phải code committed — bước verify trong plan)

- Chạy LLMDet-L + CoCa trên `data/image.png` và `data/image copy.png`
  (tái dùng script vẽ `/tmp/run_rfdetr_coca.py`, đổi detector), xuất
  `data/*_result_llmdet_coca_{imagenet,lvis}.jpg`.
- In thời gian giây/ảnh (tách thời gian detect riêng) và số chunk/ảnh.

## Tiêu chí thành công

1. `LlmdetDetector().detect(image)` chạy không lỗi trên MPS (hoặc fallback CPU có log rõ).
2. Ảnh lưới động vật: bắt được ≥1 trong nhóm {cá sấu, cua, lạc đà} mà RF-DETR bỏ sót (kỳ vọng cả 3 — đã verify `lvis_classes.txt` có `alligator` dòng 6, `camel` dòng 188, `crab` dòng 320).
3. Ảnh giao thông: số vật bắt được không ít hơn rõ rệt so với RF-DETR (60 box), box nhìn hợp lý.
4. Có con số tốc độ thật (giây/ảnh trên MPS, kèm số chunk) để quyết định bước benchmark sau.
5. Unit test chunking + NMS pass; toàn bộ test suite cũ (21) không vỡ.

## Ngoài phạm vi (YAGNI)

- KHÔNG sửa `run_benchmark.py` / `report.py` / `app.py`.
- KHÔNG có "fast mode" vocab rút gọn.
- KHÔNG benchmark COCO/LVIS cho LLMDet (việc riêng, quyết sau khi có số tốc độ).
- KHÔNG hỗ trợ visual prompt / caption của LLMDet — chỉ detection.

## Rủi ro & ứng phó

| Rủi ro | Ứng phó |
|---|---|
| MPS thiếu op (deformable attention) | `disable_custom_kernels=True` khi load nếu cần; fallback CPU một lần như RF-DETR; nếu CPU quá chậm thì ghi nhận số liệu và dừng ở đó — vẫn đạt mục tiêu 1 & 4 |
| ~25 chunk/ảnh → quá chậm (>1 phút/ảnh) | Vẫn hoàn thành smoke (chỉ 2 ảnh); con số tốc độ chính là deliverable để quyết bước sau |
| Tên LVIS có ký tự đặc biệt (dấu gạch, ngoặc) làm tokenizer tách lạ | Chunking đo bằng tokenizer thật nên tự đúng; test khẳng định không sót class |
| post_process trả label dạng chuỗi đã ghép — map ngược về tên class | Dùng `text_labels` trong kết quả post_process (transformers ≥5 trả thẳng tên); verify ở bước smoke đầu tiên |
