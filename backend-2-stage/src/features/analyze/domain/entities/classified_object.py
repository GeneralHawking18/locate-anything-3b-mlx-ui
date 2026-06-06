"""Thực thể vật thể đã qua stage 2 (zero-shot classify)."""

from dataclasses import dataclass

from src.features.analyze.domain.entities.detection import Detection


@dataclass
class ClassifiedObject:
    """Detection kèm top-k nhãn zero-shot của crop tương ứng.

    Attributes:
        detection (Detection): Box gốc từ stage 1.
        labels (list[dict]): Top-k {"label": str, "score": float} giảm dần
            theo score — giữ nguyên shape dict như API cũ (có chủ đích,
            tránh đổi contract của classifier mà benchmark cũng đang dùng).
    """

    detection: Detection
    labels: list[dict]
