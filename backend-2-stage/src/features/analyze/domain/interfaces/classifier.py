"""Interface chuẩn cho mọi classifier stage-2 (zero-shot)."""

import abc

from PIL import Image


class IClassifier(abc.ABC):
    """Quy định chuẩn classify() cho zero-shot classifier."""

    @abc.abstractmethod
    def classify(
        self,
        crops: list[Image.Image],
        top_k: int = 3,
        label_set: str | None = None,
    ) -> list[list[dict]]:
        """Phân loại từng crop theo bộ nhãn cho trước.

        Args:
            crops (list[Image.Image]): Các crop vật thể.
            top_k (int): Số nhãn trả về mỗi crop.
            label_set (str | None): Bộ nhãn ("imagenet"/"lvis"/"coco"),
                None = bộ mặc định của classifier.

        Returns:
            list[list[dict]]: Mỗi crop một danh sách top_k
                {"label": str, "score": float} giảm dần theo score.
        """
        ...
