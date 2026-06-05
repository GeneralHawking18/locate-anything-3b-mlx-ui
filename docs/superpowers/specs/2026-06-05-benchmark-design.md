# Thiết kế: Benchmark End-to-End — 2 Detector × 2 Classifier trên COCO val2017

**Ngày:** 2026-06-05
**Trạng thái:** Đã duyệt
**Tiền đề:** Pipeline 2-stage đã hoàn thành (spec 2026-06-04). Câu hỏi cần trả lời: "đổi model khác có tốt hơn không?" — đo khách quan bằng dataset có nhãn chuẩn.

## Mục tiêu

So sánh khách quan các tổ hợp model cho pipeline 2-stage, trên dataset COCO val2017 có ground truth, xuất báo cáo xếp hạng kèm tốc độ/RAM để quyết định model nào dùng trong app.

## Ma trận so sánh

|  | CoCa ViT-L-14 (baseline) | SigLIP SO400M-384 (challenger) |
|---|---|---|
| **YOLOE-26X** (prompt-free, hiện tại) | combo 1 — pipeline hiện tại | combo 2 |
| **RF-DETR seg-xxlarge** (COCO-80, đóng) | combo 3 | combo 4 |

- Dòng tham chiếu thứ 5: **RF-DETR nguyên bản** (dùng nhãn COCO nó tự dự đoán, bỏ qua stage 2) — đo xem stage 2 đóng góp hay phá điểm.
- Lý do chọn SigLIP SO400M-384 (số liệu chính thức open_clip): IN-1k 83.1% vs CoCa 75.6%; robust nhất trong mọi model mở >80% IN-1k (IN-R 95.8%, IN-A 82.5% vs CoCa 53.4%, ObjectNet 76.9%) — đáp ứng yêu cầu generalize với ảnh đa dạng.
- CoCa 91% trong paper Google (2.1B, finetuned) không có weights công khai — đã xác minh kỹ, không dùng được.

## Nguồn model

| Model | Cách load | Dung lượng |
|---|---|---|
| YOLOE-26X | đã có (`yoloe-26x-seg-pf.pt`) | 165MB |
| RF-DETR seg-xxlarge | `transformers`: `RfDetrForInstanceSegmentation.from_pretrained("Roboflow/rf-detr-seg-xxlarge")` (chỉ dùng bbox, bỏ mask) | ~150MB (38.6M params) |
| CoCa ViT-L-14 | đã có (open_clip, `laion2b_s13b_b90k`) | 2.5GB |
| SigLIP SO400M-384 | open_clip: `create_model_and_transforms("ViT-SO400M-14-SigLIP-384", pretrained="webli")` | ~3.5GB |

## Dataset & cách đo

- **COCO val2017 subset**: mặc định 300 ảnh đầu tiên theo thứ tự image_id (tham số hoá `--num-images`). Tải ảnh từ `images.cocodataset.org`, annotations từ zip chính thức (~241MB, giải nén lấy `instances_val2017.json`).
- **Không gian nhãn**: thêm bộ nhãn `"coco"` (80 class) vào classifier — zero-shot encode 80 tên class, dự đoán thẳng trong không gian nhãn của ground truth, không cần map thủ công.
- **Score mỗi detection** = `conf_detector × prob_classifier` (riêng dòng tham chiếu RF-DETR dùng score gốc).

### Ba phép đo

1. **mAP end-to-end** (pycocotools): mAP@[.5:.95] và AP50 cho 5 dòng (4 combo + tham chiếu).
2. **Accuracy trên GT crop**: crop theo box ground truth → từng classifier phân loại theo 80 class COCO → top-1/top-5 accuracy. Cô lập câu hỏi "CoCa vs SigLIP thuần phân loại", không bị nhiễu bởi detect sót/sai.
3. **Tài nguyên**: latency trung bình mỗi ảnh theo stage (detect / classify), peak RSS mỗi combo.

## Thành phần code

Tất cả trong `backend-2-stage/` (tái dùng modules sẵn có):

| File | Vai trò |
|---|---|
| `classifier.py` (sửa) | Tổng quát hoá: `ZeroShotClassifier(model_key, device, label_sets)` với registry `MODELS = {"coca": (tên, pretrained), "siglip": (...)}`. Giữ alias `CocaClassifier = ZeroShotClassifier` mặc định model "coca" để app.py và scripts cũ chạy nguyên. Cache embeddings theo cặp model×label_set: `text_embeddings_{model}_{label_set}.pt`; 2 file cache cũ của coca được map sang tên cũ (không phải build lại). |
| `coco_classes.txt` (mới) | 80 tên class COCO theo đúng thứ tự category_id |
| `benchmark/download_coco.py` | Tải N ảnh val2017 + annotations vào `benchmark/data/` (gitignored); idempotent |
| `benchmark/detector_rfdetr.py` | Adapter RF-DETR, cùng interface `detect(image, conf) -> list[Detection]` với YoloeDetector (import Detection từ detector.py) |
| `benchmark/run_benchmark.py` | CLI: chạy lần lượt 5 dòng (giải phóng model giữa các combo), ghi `benchmark/results/predictions_{combo}.json` (format COCO results), đo latency/RSS, tính mAP bằng pycocotools, chạy phép đo GT-crop; ghi `benchmark/results/metrics.json` |
| `benchmark/report.py` | Đọc metrics.json → sinh `benchmark/results/REPORT.md`: bảng xếp hạng, bảng GT-crop accuracy, bảng tài nguyên, ghi chú công bằng |
| `pyproject.toml` (sửa) | Thêm deps: `pycocotools`, `transformers` |

## Tính công bằng (bắt buộc ghi trong REPORT.md)

- RF-DETR được train trên chính COCO → lợi thế sân nhà ở stage detect; YOLOE là open-vocab tổng quát.
- SigLIP SO400M nặng hơn CoCa (~3.5GB vs 2.5GB, input 384px vs 224px) → mọi bảng kết quả kèm cột latency + RAM.
- Box của YOLOE đưa qua filter sẵn có (pad 10%, bỏ <16px, bỏ box >90% ảnh) — RF-DETR cũng qua cùng filter để công bằng.

## Xử lý lỗi & biên

- Ảnh tải hỏng → bỏ qua, log; mAP tính trên ảnh thành công (ghi số lượng trong report).
- RF-DETR không chạy được MPS (op thiếu) → fallback CPU, ghi chú trong report (latency sẽ phản ánh).
- Combo crash → ghi lỗi vào metrics.json, các combo khác vẫn chạy tiếp.

## Kiểm thử

- Unit test cho mapping category_id ↔ index của `coco_classes.txt` (80 class, đúng thứ tự COCO).
- Smoke test: `run_benchmark.py --num-images 5` chạy hết 5 dòng không lỗi trước khi chạy full 300.

## Ngoài phạm vi (YAGNI)

- SigLIP 2 (chưa có trong bảng open_clip; cân nhắc sau khi có kết quả vòng này).
- Đánh giá trên LVIS (RF-DETR chỉ biết 80 class — không công bằng).
- Đổi model mặc định trong app (quyết định SAU khi có kết quả benchmark, là thay đổi riêng).
- Đánh giá segmentation mask, frontend cho benchmark.

## Ước tính

- Tải lần đầu: ~3.5GB SigLIP + ~150MB RF-DETR + ~50MB ảnh + 241MB annotations zip.
- Thời gian chạy full (300 ảnh × 5 dòng, MPS): ~20-40 phút.
