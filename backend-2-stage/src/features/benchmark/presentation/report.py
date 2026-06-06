"""Sinh benchmark/results/REPORT.md từ metrics.json.

Usage: uv run python -m src.features.benchmark.presentation.report
"""

import json

from src.core.config import settings

RESULTS_DIR = settings.BENCHMARK_DIR / "results"

PIPELINE_NAMES = {
    "combo1": "YOLOE-26X + CoCa ViT-L-14 (baseline)",
    "combo2": "YOLOE-26X + SigLIP SO400M-384",
    "combo3": "RF-DETR seg-xxlarge + CoCa ViT-L-14",
    "combo4": "RF-DETR seg-xxlarge + SigLIP SO400M-384",
    "rfdetr_ref": "RF-DETR seg-xxlarge raw (bỏ stage 2 — tham chiếu)",
}
CLASSIFIER_NAMES = {
    "gtcrop_coca": "CoCa ViT-L-14 (2.5GB, 224px)",
    "gtcrop_siglip": "SigLIP SO400M-384 (3.5GB, 384px)",
}

FAIRNESS_NOTES = """\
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
"""


def build_report(metrics: dict) -> str:
    tasks = metrics["tasks"]
    lines = [
        "# Benchmark 2 Detector × 2 Classifier — COCO val2017",
        "",
        f"- Số ảnh yêu cầu: {metrics['num_images_requested']} — "
        f"conf detector: {metrics['conf']}",
        "",
        "## Xếp hạng end-to-end (mAP, pycocotools)",
        "",
        "| # | Pipeline | mAP@[.5:.95] | AP50 | detect ms/ảnh | classify ms/ảnh "
        "| peak RSS (MB) | device | ảnh OK | ảnh lỗi |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [tasks.get(k, {"task": k, "error": "not run"}) for k in PIPELINE_NAMES]
    ok_rows = sorted((r for r in rows if "error" not in r),
                     key=lambda r: r["map"], reverse=True)
    err_rows = [r for r in rows if "error" in r]
    for i, r in enumerate(ok_rows, 1):
        dev = r["detector_device"]
        if r.get("detector_fell_back_to_cpu"):
            dev += " (CPU fallback)"
        lines.append(
            f"| {i} | {PIPELINE_NAMES[r['task']]} | {r['map']:.4f} "
            f"| {r['ap50']:.4f} | {r['detect_ms_per_image']:.0f} "
            f"| {r['classify_ms_per_image']:.0f} | {r['peak_rss_mb']:.0f} "
            f"| {dev} | {r['num_images_ok']} | {r['num_images_failed']} |")
    for r in err_rows:
        lines.append(
            f"| — | {PIPELINE_NAMES[r['task']]} | LỖI: {r['error']} "
            f"| — | — | — | — | — | — | — |")

    lines += [
        "",
        "## Phân loại thuần trên GT crop (80 class COCO)",
        "",
        "| Classifier | top-1 | top-5 | số crop | classify ms/ảnh | peak RSS (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for key, name in CLASSIFIER_NAMES.items():
        r = tasks.get(key, {"error": "not run"})
        if "error" in r:
            lines.append(f"| {name} | LỖI: {r['error']} | — | — | — | — |")
        else:
            lines.append(
                f"| {name} | {r['top1_acc']:.2%} | {r['top5_acc']:.2%} "
                f"| {r['num_crops']} | {r['classify_ms_per_image']:.0f} "
                f"| {r['peak_rss_mb']:.0f} |")

    lines += ["", FAIRNESS_NOTES.rstrip("\n")]
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    out = RESULTS_DIR / "REPORT.md"
    out.write_text(build_report(metrics), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
