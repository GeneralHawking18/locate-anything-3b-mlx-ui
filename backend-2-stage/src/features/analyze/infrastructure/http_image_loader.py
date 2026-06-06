"""Nạp ảnh từ URL (httpx) hoặc base64 — hiện thực IImageLoader."""

import base64
import io

import httpx
from PIL import Image

from src.features.analyze.domain.exceptions import ImageLoadError
from src.features.analyze.domain.interfaces.image_loader import IImageLoader


class HttpImageLoader(IImageLoader):
    """Tải và giải mã ảnh đầu vào thành PIL RGB."""

    async def load(
        self,
        image_url: str | None = None,
        image_base64: str | None = None,
    ) -> Image.Image:
        """Nạp ảnh từ URL (ưu tiên) hoặc base64.

        Raises:
            ImageLoadError: Mạng lỗi, HTTP lỗi, hoặc bytes không phải ảnh.
        """
        try:
            if image_url:
                async with httpx.AsyncClient(
                    timeout=20.0, follow_redirects=True
                ) as client:
                    r = await client.get(image_url)
                    r.raise_for_status()
                raw = r.content
            else:
                raw = base64.b64decode(image_base64.split(",")[-1])
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            raise ImageLoadError(str(e)) from e
