from PIL import Image

from src.features.analyze.application.use_cases.analyze_image import (
    AnalyzeImageCommand,
    AnalyzeImageUseCase,
)
from src.features.analyze.domain.entities.detection import Detection


class FakeDetector:
    """IDetector giả: trả đúng danh sách cho trước."""

    def __init__(self, detections):
        self.detections = detections

    def detect(self, image, conf=0.25):
        return self.detections


class FakeClassifier:
    """IClassifier giả: 'cat' cho mọi crop, ghi lại tham số nhận được."""

    def __init__(self):
        self.calls = []

    def classify(self, crops, top_k=3, label_set=None):
        self.calls.append((len(crops), top_k, label_set))
        return [[{"label": "cat", "score": 0.9}] for _ in crops]


def test_execute_filters_scene_and_tiny_boxes_then_classifies_rest():
    image = Image.new("RGB", (1000, 1000))
    dets = [
        Detection("scene", 0.9, 0, 0, 1000, 1000),  # phủ >90% ảnh -> loại
        Detection("tiny", 0.9, 0, 0, 10, 10),       # quá nhỏ -> loại
        Detection("ok", 0.9, 100, 100, 300, 300),   # giữ
    ]
    classifier = FakeClassifier()
    use_case = AnalyzeImageUseCase(detector=FakeDetector(dets), classifier=classifier)

    result = use_case.execute(
        AnalyzeImageCommand(image=image, top_k=2, label_set="lvis")
    )

    assert [r.detection.label for r in result] == ["ok"]
    assert result[0].labels == [{"label": "cat", "score": 0.9}]
    assert classifier.calls == [(1, 2, "lvis")]  # 1 crop, đúng top_k + label_set


def test_execute_suppresses_duplicate_boxes_on_same_object():
    """Box nằm gọn trong box score cao hơn (cùng một vật) phải bị loại.

    Tái hiện bug: con gấu bị detect 2 box chồng nhau, box nhỏ bên trong
    được classifier gán nhầm 'Border Terrier 31%'.
    """
    image = Image.new("RGB", (1000, 1000))
    dets = [
        Detection("bear", 0.95, 100, 100, 500, 500),     # box chính
        Detection("dog", 0.40, 150, 200, 350, 450),      # nằm gọn trong bear -> loại
        Detection("cat2", 0.90, 600, 600, 900, 900),     # vật khác, tách biệt -> giữ
    ]
    use_case = AnalyzeImageUseCase(
        detector=FakeDetector(dets), classifier=FakeClassifier()
    )

    result = use_case.execute(AnalyzeImageCommand(image=image))

    assert [r.detection.label for r in result] == ["bear", "cat2"]


def test_execute_with_no_detections_returns_empty_list():
    use_case = AnalyzeImageUseCase(
        detector=FakeDetector([]), classifier=FakeClassifier()
    )
    command = AnalyzeImageCommand(image=Image.new("RGB", (100, 100)))
    assert use_case.execute(command) == []
