"""Thực thể vật thể do VLM định vị, toạ độ trên lưới 1000x1000."""

from dataclasses import dataclass


@dataclass
class LocatedObject:
    """Một vật thể model trả về qua tag <box>.

    Thứ tự field giữ nguyên như schema cũ (label, confidence, ymin, xmin,
    ymax, xmax) để asdict() ra JSON cùng thứ tự key với API cũ.

    Attributes:
        label (str): Nhãn từ <ref> (hoặc prompt fallback), tối đa 40 ký tự.
        confidence (float | None): Output text không có confidence — luôn None.
        ymin (int): Toạ độ chuẩn hoá 0..1000.
        xmin (int): Toạ độ chuẩn hoá 0..1000.
        ymax (int): Toạ độ chuẩn hoá 0..1000.
        xmax (int): Toạ độ chuẩn hoá 0..1000.
    """

    label: str
    confidence: float | None
    ymin: int
    xmin: int
    ymax: int
    xmax: int
