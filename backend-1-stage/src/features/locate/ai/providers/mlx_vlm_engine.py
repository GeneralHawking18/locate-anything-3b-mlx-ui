"""MLX VLM engine — TOÀN BỘ import mlx_vlm bị nhốt trong file này.

Đổi backend (vd ONNX) = viết provider mới implement IVlmEngine,
không file nào khác phải sửa.
"""

import os
import tempfile

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image

from src.core.config import settings
from src.core.logging import logger
from src.features.locate.domain.interfaces.vlm_engine import IVlmEngine


class MlxVlmEngine(IVlmEngine):
    """Nạp LocateAnything-3B (MLX) một lần lúc khởi tạo; infer() blocking."""

    def __init__(self, model_path: str | None = None):
        """Nạp model + processor + config từ thư mục weights.

        Args:
            model_path (str | None): Override đường dẫn (mặc định
                settings.MODEL_PATH = artifacts/local_model).
        """
        path = str(model_path or settings.MODEL_PATH)
        self.model, self.processor = load(path)
        self.config = load_config(path)
        logger.info(f"[MlxVlmEngine] Model loaded from {path}")

    def infer(self, image: Image.Image, prompt: str) -> str:
        """Sinh text từ ảnh + prompt.

        mlx_vlm generate() nhận list đường dẫn file (không nhận PIL Image)
        -> ghi ảnh ra file tạm rồi xoá sau khi xong.
        """
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(tmp, format="JPEG")
            tmp_path = tmp.name
        try:
            fmt = apply_chat_template(
                self.processor, self.config, prompt, num_images=1
            )
            result = generate(
                self.model, self.processor, fmt, [tmp_path],
                max_tokens=settings.MAX_TOKENS, temp=0.0,
            )
            return result.text if hasattr(result, "text") else result
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
