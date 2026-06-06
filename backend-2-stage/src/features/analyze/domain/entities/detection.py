"""Thực thể kết quả phát hiện vật thể (stage 1)."""

from dataclasses import dataclass


@dataclass
class Detection:
    """Một vật thể do detector phát hiện, toạ độ pixel tuyệt đối.

    Attributes:
        label (str): Nhãn thô từ detector.
        confidence (float): Độ tin cậy 0..1.
        x1 (int): Toạ độ trái.
        y1 (int): Toạ độ trên.
        x2 (int): Toạ độ phải.
        y2 (int): Toạ độ dưới.
    """

    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
