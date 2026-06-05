# Benchmark 2 Detector × 2 Classifier — COCO val2017

- Số ảnh yêu cầu: 300 — conf detector: 0.25

## Xếp hạng end-to-end (mAP, pycocotools)

| # | Pipeline | mAP@[.5:.95] | AP50 | detect ms/ảnh | classify ms/ảnh | peak RSS (MB) | device | ảnh OK | ảnh lỗi |
|---|---|---|---|---|---|---|---|---|---|
| 1 | RF-DETR seg-xxlarge raw (bỏ stage 2 — tham chiếu) | 0.5485 | 0.7022 | 225 | 0 | 996 | mps | 300 | 0 |
| 2 | RF-DETR seg-xxlarge + CoCa ViT-L-14 | 0.3704 | 0.4540 | 213 | 417 | 5442 | mps | 300 | 0 |
| 3 | YOLOE-26X + CoCa ViT-L-14 (baseline) | 0.2755 | 0.3477 | 157 | 518 | 5739 | mps | 300 | 0 |
| 4 | RF-DETR seg-xxlarge + SigLIP SO400M-384 | 0.2431 | 0.2901 | 229 | 1903 | 7269 | mps | 300 | 0 |
| 5 | YOLOE-26X + SigLIP SO400M-384 | 0.1932 | 0.2374 | 185 | 2739 | 7568 | mps | 300 | 0 |

## Phân loại thuần trên GT crop (80 class COCO)

| Classifier | top-1 | top-5 | số crop | classify ms/ảnh | peak RSS (MB) |
|---|---|---|---|---|---|
| CoCa ViT-L-14 (2.5GB, 224px) | 60.37% | 86.25% | 1804 | 271 | 5346 |
| SigLIP SO400M-384 (3.5GB, 384px) | 35.59% | 56.10% | 1804 | 1131 | 7178 |

## Ghi chú công bằng

- **RF-DETR có lợi thế sân nhà**: được train trên chính COCO; YOLOE-26X là
  open-vocabulary tổng quát, không tối ưu cho 80 class COCO.
- **SigLIP SO400M nặng hơn CoCa** (~3.5GB vs 2.5GB, input 384px vs 224px) —
  đọc accuracy phải kèm cột latency + RAM.
- **Cùng bộ lọc box cho cả hai detector** (bộ lọc sẵn có của app, áp cho cả
  5 dòng kể cả dòng tham chiếu): pad 10%, bỏ box <16px, bỏ box phủ >90% ảnh.
- **mAP đo tại điểm vận hành của app** (conf detector trong cột cấu hình),
  không phải threshold thấp như eval COCO chuẩn — giá trị tuyệt đối thấp hơn
  số liệu gốc của các model là bình thường; chỉ so sánh tương đối giữa 5 dòng.
- **GT-crop accuracy** crop theo box ground truth với cùng xử lý crop của
  pipeline (pad 10%, bỏ box <16px, bỏ vùng iscrowd) — cô lập chất lượng
  phân loại khỏi chất lượng detect.
- **Peak RSS** đo bằng ru_maxrss của subprocess từng dòng (gồm cả Python
  runtime + weights + activations).
