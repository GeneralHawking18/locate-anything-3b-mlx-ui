from src.features.benchmark.presentation.report import build_report

FIXTURE = {
    "num_images_requested": 300,
    "conf": 0.25,
    "tasks": {
        "combo1": {
            "task": "combo1", "detector": "yoloe", "classifier": "coca",
            "detector_device": "mps", "detector_fell_back_to_cpu": False,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1500, "map": 0.21, "ap50": 0.35,
            "detect_ms_per_image": 120.0, "classify_ms_per_image": 80.0,
            "peak_rss_mb": 4100.0,
        },
        "combo2": {
            "task": "combo2", "detector": "yoloe", "classifier": "siglip",
            "detector_device": "mps", "detector_fell_back_to_cpu": False,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1500, "map": 0.25, "ap50": 0.40,
            "detect_ms_per_image": 120.0, "classify_ms_per_image": 150.0,
            "peak_rss_mb": 6200.0,
        },
        "combo3": {"task": "combo3", "error": "subprocess exit code 1"},
        "combo4": {"task": "combo4", "error": "subprocess exit code 1"},
        "rfdetr_ref": {
            "task": "rfdetr_ref", "detector": "rfdetr", "classifier": None,
            "detector_device": "cpu", "detector_fell_back_to_cpu": True,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1400, "map": 0.45, "ap50": 0.62,
            "detect_ms_per_image": 900.0, "classify_ms_per_image": 0.0,
            "peak_rss_mb": 3000.0,
        },
        "gtcrop_coca": {
            "task": "gtcrop_coca", "classifier": "coca",
            "classifier_device": "mps", "num_images_ok": 298,
            "num_images_failed": 2, "num_crops": 2100,
            "top1_acc": 0.61, "top5_acc": 0.88,
            "classify_ms_per_image": 70.0, "peak_rss_mb": 3900.0,
        },
        "gtcrop_siglip": {
            "task": "gtcrop_siglip", "classifier": "siglip",
            "classifier_device": "mps", "num_images_ok": 298,
            "num_images_failed": 2, "num_crops": 2100,
            "top1_acc": 0.72, "top5_acc": 0.94,
            "classify_ms_per_image": 140.0, "peak_rss_mb": 6000.0,
        },
    },
}


def test_ranking_sorted_by_map_desc():
    report = build_report(FIXTURE)
    # rfdetr_ref (0.45) phải đứng trên combo2 (0.25), combo2 trên combo1 (0.21)
    pos_ref = report.index("RF-DETR seg-xxlarge raw")
    pos_c2 = report.index("YOLOE-26X + SigLIP")
    pos_c1 = report.index("YOLOE-26X + CoCa")
    assert pos_ref < pos_c2 < pos_c1


def test_failed_combos_appear_with_error():
    report = build_report(FIXTURE)
    assert report.count("subprocess exit code 1") == 2


def test_gtcrop_table_and_fairness_notes_present():
    report = build_report(FIXTURE)
    assert "61.00%" in report          # top-1 coca
    assert "94.00%" in report          # top-5 siglip
    assert "Ghi chú công bằng" in report
    assert "lợi thế sân nhà" in report
    assert "CPU fallback" in report    # rfdetr_ref chạy cpu


def test_image_counts_reported():
    report = build_report(FIXTURE)
    assert "300" in report   # số ảnh yêu cầu
    assert "298" in report   # số ảnh chạy thành công
