"""Pydantic schemas + chuyển đổi entity -> JSON cho API analyze.

Giữ nguyên 100% contract cũ: key "yoloe_label", "imagenet_labels"
(kể cả khi label_set là lvis — tên key là contract, không đổi).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.features.analyze.domain.entities.classified_object import ClassifiedObject


class AnalyzeRequest(BaseModel):
    """Body của POST /api/analyze.

    Attributes:
        image_url (str | None): URL ảnh (ưu tiên nếu có cả hai).
        image_base64 (str | None): Ảnh base64 (chấp nhận data-URL).
        conf (float): Ngưỡng confidence detector.
        top_k (int): Số nhãn mỗi vật thể.
        labels (str): Bộ nhãn zero-shot.
    """

    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    conf: float = Field(default=0.25, ge=0.01, le=0.99)
    top_k: int = Field(default=3, ge=1, le=10)
    labels: Literal["imagenet", "lvis"] = "imagenet"


def present_objects(objects: list[ClassifiedObject]) -> list[dict]:
    """ClassifiedObject -> dict đúng từng key như API cũ."""
    return [
        {
            "bbox": {
                "x1": o.detection.x1,
                "y1": o.detection.y1,
                "x2": o.detection.x2,
                "y2": o.detection.y2,
            },
            "yoloe_label": o.detection.label,
            "confidence": round(o.detection.confidence, 3),
            "imagenet_labels": o.labels,
        }
        for o in objects
    ]
