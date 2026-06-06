import base64
import io

import pytest
from PIL import Image

from src.features.analyze.domain.exceptions import ImageLoadError
from src.features.analyze.infrastructure.http_image_loader import HttpImageLoader


def _png_base64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def test_load_decodes_data_url_base64():
    image = await HttpImageLoader().load(image_base64=_png_base64())
    assert image.size == (8, 8)
    assert image.mode == "RGB"


async def test_load_raises_typed_error_on_invalid_payload():
    with pytest.raises(ImageLoadError):
        await HttpImageLoader().load(image_base64="garbage-not-an-image")
