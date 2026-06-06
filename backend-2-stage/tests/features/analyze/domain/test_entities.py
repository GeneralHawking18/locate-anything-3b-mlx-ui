from src.features.analyze.domain.entities.classified_object import ClassifiedObject
from src.features.analyze.domain.entities.detection import Detection


def test_detection_holds_pixel_coordinates():
    det = Detection(label="cat", confidence=0.9, x1=1, y1=2, x2=3, y2=4)
    assert (det.x1, det.y1, det.x2, det.y2) == (1, 2, 3, 4)


def test_classified_object_wraps_detection_with_labels():
    det = Detection(label="cat", confidence=0.9, x1=1, y1=2, x2=3, y2=4)
    obj = ClassifiedObject(detection=det, labels=[{"label": "tabby", "score": 0.8}])
    assert obj.detection is det
    assert obj.labels[0]["label"] == "tabby"
