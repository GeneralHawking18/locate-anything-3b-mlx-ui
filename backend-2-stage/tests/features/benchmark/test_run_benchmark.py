from PIL import Image

from src.features.benchmark.application.run_benchmark import (
    ALL_TASKS,
    DETECT_TASKS,
    filter_and_crop,
    to_coco_result,
)
from src.features.analyze.domain.entities.detection import Detection


def test_to_coco_result_converts_xyxy_to_xywh():
    det = Detection(label="person", confidence=0.8, x1=10, y1=20, x2=110, y2=220)
    r = to_coco_result(42, det, 1, 0.8 * 0.5)
    assert r == {"image_id": 42, "category_id": 1,
                 "bbox": [10, 20, 100, 200], "score": 0.4}


def test_filter_and_crop_applies_app_box_filters():
    image = Image.new("RGB", (1000, 1000))
    dets = [
        Detection("scene", 0.9, 0, 0, 1000, 1000),  # phủ >90% ảnh -> loại
        Detection("tiny", 0.9, 0, 0, 10, 10),       # <16px sau pad -> loại
        Detection("ok", 0.9, 100, 100, 300, 300),   # giữ
    ]
    kept, crops = filter_and_crop(image, dets)
    assert [d.label for d in kept] == ["ok"]
    assert crops[0].size == (240, 240)  # box 200px + pad 10% mỗi phía


def test_task_matrix_is_complete():
    # 4 combo + 1 dòng tham chiếu + 2 GT-crop = 7 task
    assert len(ALL_TASKS) == 7
    assert DETECT_TASKS["combo1"] == ("yoloe", "coca")
    assert DETECT_TASKS["combo2"] == ("yoloe", "siglip")
    assert DETECT_TASKS["combo3"] == ("rfdetr", "coca")
    assert DETECT_TASKS["combo4"] == ("rfdetr", "siglip")
    assert DETECT_TASKS["rfdetr_ref"] == ("rfdetr", None)
