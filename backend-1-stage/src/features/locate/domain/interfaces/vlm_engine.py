"""Interface chuẩn cho engine VLM sinh text từ ảnh + prompt."""

import abc

from PIL import Image


class IVlmEngine(abc.ABC):
    """Quy định chuẩn infer() cho mọi VLM backend (MLX, ONNX...)."""

    @abc.abstractmethod
    def infer(self, image: Image.Image, prompt: str) -> str:
        """Sinh text output (chứa tag <ref>/<box>) — blocking.

        Args:
            image (Image.Image): Ảnh RGB.
            prompt (str): Câu lệnh định vị.

        Returns:
            str: Raw text từ model.
        """
        ...
