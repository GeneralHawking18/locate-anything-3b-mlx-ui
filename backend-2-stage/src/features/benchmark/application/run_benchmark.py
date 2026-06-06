"""Benchmark end-to-end: 2 detector x 2 classifier (+ RF-DETR tham chiếu) trên COCO val2017.

Parent mode (mặc định): chạy mỗi task trong 1 subprocess (cô lập crash, đo peak
RSS sạch, model tự giải phóng khi process kết thúc), merge thành results/metrics.json.
Child mode (--task X): chạy đúng 1 task, ghi results/metrics_X.json.

Usage:
  uv run python -m src.features.benchmark.application.run_benchmark --num-images 5    # smoke
  uv run python -m src.features.benchmark.application.run_benchmark                   # full 300 ảnh
  uv run python -m src.features.benchmark.application.run_benchmark --tasks combo1 rfdetr_ref
"""

import argparse
import json
import resource
import subprocess
import sys
import time

from PIL import Image

from src.core.config import PROJECT_ROOT, settings
from src.features.benchmark.infrastructure.coco_categories import (
    CATEGORY_IDS,
    NAME_TO_CATEGORY_ID,
)
# benchmark tiêu thụ pipeline của analyze (one-way dependency, không bao giờ ngược lại)
from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)

DATA_DIR = settings.BENCHMARK_DIR / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
RESULTS_DIR = settings.BENCHMARK_DIR / "results"

# task -> (detector, classifier | None = dòng tham chiếu RF-DETR nguyên bản)
DETECT_TASKS = {
    "combo1": ("yoloe", "coca"),
    "combo2": ("yoloe", "siglip"),
    "combo3": ("rfdetr", "coca"),
    "combo4": ("rfdetr", "siglip"),
    "rfdetr_ref": ("rfdetr", None),
}
GTCROP_TASKS = {"gtcrop_coca": "coca", "gtcrop_siglip": "siglip"}
ALL_TASKS = [*DETECT_TASKS, *GTCROP_TASKS]


def to_coco_result(img_id: int, det, category_id: int, score: float) -> dict:
    """COCO results format: bbox là [x, y, width, height] pixel."""
    return {
        "image_id": img_id,
        "category_id": category_id,
        "bbox": [det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1],
        "score": round(float(score), 5),
    }


def filter_and_crop(image, detections):
    """Bộ lọc box của app (boxes.py): bỏ box cảnh nền, pad 10%, bỏ box nhỏ.

    Áp cho CẢ HAI detector để công bằng (ghi trong REPORT.md).
    """
    img_w, img_h = image.size
    kept, crops = [], []
    for det in detections:
        if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
            continue
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2,
                                          img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))
    return kept, crops


def open_image(coco, img_id):
    path = IMAGES_DIR / coco.imgs[img_id]["file_name"]
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:  # ảnh hỏng/thiếu -> bỏ qua, đếm vào num_images_failed
        print(f"  skip image {img_id}: {e}")
        return None


def load_coco(num_images: int):
    from pycocotools.coco import COCO
    coco = COCO(str(ANN_FILE))
    # an toàn: tên + id category trong annotations phải khớp coco_classes.txt
    assert sorted(coco.cats) == CATEGORY_IDS
    assert all(c["name"] in NAME_TO_CATEGORY_ID for c in coco.cats.values())
    return coco, sorted(coco.imgs.keys())[:num_images]


def make_detector(kind: str):
    if kind == "yoloe":
        from src.features.analyze.ai.models.yoloe_detector import YoloeDetector
        return YoloeDetector()
    from src.features.analyze.ai.models.rfdetr_detector import RfDetrDetector
    return RfDetrDetector()


def make_classifier(model_key: str):
    from src.features.analyze.ai.models.zero_shot_classifier import ZeroShotClassifier
    return ZeroShotClassifier(model_key=model_key, label_sets=("coco",))


def evaluate_map(coco, predictions: list[dict], img_ids: list[int]):
    """mAP@[.5:.95] và AP50 (bbox) trên đúng các ảnh đã chạy thành công."""
    if not predictions:
        return 0.0, 0.0
    from pycocotools.cocoeval import COCOeval
    dt = coco.loadRes(predictions)
    ev = COCOeval(coco, dt, iouType="bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return round(float(ev.stats[0]), 4), round(float(ev.stats[1]), 4)


def run_detect_task(task: str, num_images: int, conf: float) -> dict:
    detector_kind, classifier_key = DETECT_TASKS[task]
    coco, img_ids = load_coco(num_images)
    detector = make_detector(detector_kind)
    classifier = make_classifier(classifier_key) if classifier_key else None

    predictions, ok_ids, failed = [], [], 0
    detect_s = classify_s = 0.0
    for img_id in img_ids:
        image = open_image(coco, img_id)
        if image is None:
            failed += 1
            continue
        t0 = time.perf_counter()
        detections = detector.detect(image, conf=conf)
        detect_s += time.perf_counter() - t0
        kept, crops = filter_and_crop(image, detections)
        if classifier is None:
            # dòng tham chiếu: nhãn + score gốc của RF-DETR, bỏ qua stage 2
            for det in kept:
                cat_id = NAME_TO_CATEGORY_ID.get(det.label)
                if cat_id is not None:  # phòng hờ nhãn 'N/A'
                    predictions.append(
                        to_coco_result(img_id, det, cat_id, det.confidence))
        else:
            t0 = time.perf_counter()
            labels_per_crop = classifier.classify(crops, top_k=1, label_set="coco")
            classify_s += time.perf_counter() - t0
            for det, labels in zip(kept, labels_per_crop):
                top1 = labels[0]
                # score = conf detector x prob classifier (theo spec)
                predictions.append(to_coco_result(
                    img_id, det, NAME_TO_CATEGORY_ID[top1["label"]],
                    det.confidence * top1["score"],
                ))
        ok_ids.append(img_id)

    (RESULTS_DIR / f"predictions_{task}.json").write_text(json.dumps(predictions))
    map_, ap50 = evaluate_map(coco, predictions, ok_ids)
    n_ok = len(ok_ids)
    return {
        "task": task,
        "detector": detector_kind,
        "classifier": classifier_key,
        "detector_device": detector.device,
        "detector_fell_back_to_cpu": getattr(detector, "fell_back_to_cpu", False),
        "num_images_ok": n_ok,
        "num_images_failed": failed,
        "num_predictions": len(predictions),
        "map": map_,
        "ap50": ap50,
        "detect_ms_per_image": round(1000 * detect_s / max(n_ok, 1), 1),
        "classify_ms_per_image": round(1000 * classify_s / max(n_ok, 1), 1),
    }


def run_gtcrop_task(task: str, num_images: int) -> dict:
    """Phân loại thuần trên crop ground truth -> top-1/top-5 accuracy.

    Crop xử lý y như pipeline (pad 10%, bỏ box <16px) để điều kiện đầu vào
    classifier giống lúc chạy thật; bỏ vùng iscrowd.
    """
    model_key = GTCROP_TASKS[task]
    coco, img_ids = load_coco(num_images)
    classifier = make_classifier(model_key)

    top1_hits = top5_hits = total = 0
    classify_s = 0.0
    n_ok = failed = 0
    for img_id in img_ids:
        image = open_image(coco, img_id)
        if image is None:
            failed += 1
            continue
        n_ok += 1
        img_w, img_h = image.size
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
        crops, gt_names = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = expand_and_clamp(x, y, x + w, y + h, img_w, img_h)
            if is_too_small(x1, y1, x2, y2):
                continue
            crops.append(image.crop((x1, y1, x2, y2)))
            gt_names.append(coco.cats[ann["category_id"]]["name"])
        if not crops:
            continue
        t0 = time.perf_counter()
        preds = classifier.classify(crops, top_k=5, label_set="coco")
        classify_s += time.perf_counter() - t0
        for gt, pred in zip(gt_names, preds):
            labels = [p["label"] for p in pred]
            top1_hits += labels[0] == gt
            top5_hits += gt in labels
            total += 1
    return {
        "task": task,
        "classifier": model_key,
        "classifier_device": classifier.device,
        "num_images_ok": n_ok,
        "num_images_failed": failed,
        "num_crops": total,
        "top1_acc": round(top1_hits / max(total, 1), 4),
        "top5_acc": round(top5_hits / max(total, 1), 4),
        "classify_ms_per_image": round(1000 * classify_s / max(n_ok, 1), 1),
    }


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss: bytes trên macOS, KB trên Linux
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)


def run_child(task: str, num_images: int, conf: float) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    if task in DETECT_TASKS:
        metrics = run_detect_task(task, num_images, conf)
    else:
        metrics = run_gtcrop_task(task, num_images)
    metrics["peak_rss_mb"] = peak_rss_mb()
    (RESULTS_DIR / f"metrics_{task}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def run_parent(tasks: list[str], num_images: int, conf: float) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    merged = {"num_images_requested": num_images, "conf": conf, "tasks": {}}
    for task in tasks:
        print(f"\n=== {task} ===")
        frag = RESULTS_DIR / f"metrics_{task}.json"
        frag.unlink(missing_ok=True)  # không bao giờ dùng lại fragment cũ
        proc = subprocess.run(
            [sys.executable, "-m",
             "src.features.benchmark.application.run_benchmark",
             "--task", task,
             "--num-images", str(num_images), "--conf", str(conf)],
            cwd=PROJECT_ROOT,
        )
        if proc.returncode == 0 and frag.exists():
            merged["tasks"][task] = json.loads(frag.read_text())
        else:
            # combo crash -> ghi lỗi, các combo khác vẫn chạy tiếp (theo spec)
            merged["tasks"][task] = {
                "task": task, "error": f"subprocess exit code {proc.returncode}"}
        # ghi sau MỖI task để giữ kết quả nếu parent bị ngắt giữa chừng
        (RESULTS_DIR / "metrics.json").write_text(json.dumps(merged, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-images", type=int, default=300)
    parser.add_argument("--conf", type=float, default=0.25,
                        help="ngưỡng conf detector (điểm vận hành của app)")
    parser.add_argument("--task", choices=ALL_TASKS,
                        help="child mode: chạy đúng 1 task")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS,
                        default=ALL_TASKS, help="parent mode: subset task")
    args = parser.parse_args()
    if not ANN_FILE.exists():
        sys.exit("Thiếu data. Chạy: uv run python -m src.features.benchmark.infrastructure.download_coco")
    if args.task:
        run_child(args.task, args.num_images, args.conf)
    else:
        run_parent(args.tasks, args.num_images, args.conf)


if __name__ == "__main__":
    main()
