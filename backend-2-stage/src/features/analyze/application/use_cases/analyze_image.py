"""Use Case điều phối pipeline 2 stage: detect -> lọc box -> classify."""

from dataclasses import dataclass

from PIL import Image

from src.core.logging import logger
from src.features.analyze.domain.entities.classified_object import ClassifiedObject
from src.features.analyze.domain.interfaces.classifier import IClassifier
from src.features.analyze.domain.interfaces.detector import IDetector
from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    dedupe_boxes,
    expand_and_clamp,
    is_too_small,
)


@dataclass
class AnalyzeImageCommand:
    """Input cho use case phân tích ảnh.

    Attributes:
        image (Image.Image): Ảnh RGB đầu vào.
        conf (float): Ngưỡng confidence detector.
        top_k (int): Số nhãn classifier trả về mỗi vật thể.
        label_set (str): Bộ nhãn zero-shot ("imagenet" | "lvis").
    """

    image: Image.Image
    conf: float = 0.25
    top_k: int = 3
    label_set: str = "imagenet"


@dataclass
class AnalyzeImageUseCase:
    """Thin orchestrator: detect -> box_rules lọc/crop -> classify.

    Attributes:
        detector (IDetector): Stage 1.
        classifier (IClassifier): Stage 2.
    """

    detector: IDetector
    classifier: IClassifier

    def execute(self, command: AnalyzeImageCommand) -> list[ClassifiedObject]:
        """Chạy pipeline trên một ảnh.

        Args:
            command (AnalyzeImageCommand): Ảnh + tham số pipeline.

        Returns:
            list[ClassifiedObject]: Vật thể đã lọc và phân loại
                (rỗng nếu không phát hiện gì).
        """
        detections = self.detector.detect(command.image, conf=command.conf)
        img_w, img_h = command.image.size

        # Loại box scene-level TRƯỚC khi dedup — nếu không, box nền phủ cả ảnh
        # sẽ "nuốt" các vật thật nằm bên trong nó.
        detections = [
            det for det in detections
            if not covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h)
        ]
        # Khử box trùng trên cùng một vật (detector có thể bắt 1 vật ra 2 box
        # chồng nhau, box phụ sẽ bị classifier gán nhãn sai). Idempotent với
        # detector đã tự NMS (LLMDet).
        detections = dedupe_boxes(detections)

        kept, crops = [], []
        for det in detections:
            x1, y1, x2, y2 = expand_and_clamp(
                det.x1, det.y1, det.x2, det.y2, img_w, img_h
            )
            if is_too_small(x1, y1, x2, y2):
                continue
            kept.append(det)
            crops.append(command.image.crop((x1, y1, x2, y2)))

        labels_per_crop = self.classifier.classify(
            crops, top_k=command.top_k, label_set=command.label_set
        )
        logger.info(
            f"[AnalyzeImage] giữ {len(kept)}/{len(detections)} box sau bộ lọc"
        )
        return [
            ClassifiedObject(detection=det, labels=labels)
            for det, labels in zip(kept, labels_per_crop)
        ]
