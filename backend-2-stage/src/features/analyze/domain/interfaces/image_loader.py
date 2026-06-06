"""Interface nạp ảnh đầu vào từ URL hoặc base64."""

import abc

from PIL import Image


class IImageLoader(abc.ABC):
    """Quy định chuẩn load() cho mọi nguồn ảnh."""

    @abc.abstractmethod
    async def load(
        self,
        image_url: str | None = None,
        image_base64: str | None = None,
    ) -> Image.Image:
        """Nạp ảnh RGB từ URL hoặc chuỗi base64.

        Raises:
            ImageLoadError: Khi không tải hoặc giải mã được ảnh.
        """
        ...
