"""Interface chuẩn cho mọi detector stage-1."""

import abc

from PIL import Image

from src.features.analyze.domain.entities.detection import Detection


class IDetector(abc.ABC):
    """Quy định chuẩn detect() mà mọi adapter detector phải theo."""

    @abc.abstractmethod
    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        """Phát hiện vật thể trong ảnh, trả box toạ độ pixel.

        Args:
            image (Image.Image): Ảnh RGB.
            conf (float): Ngưỡng confidence tối thiểu.

        Returns:
            list[Detection]: Các vật thể tìm thấy (rỗng nếu không có).
        """
        ...
