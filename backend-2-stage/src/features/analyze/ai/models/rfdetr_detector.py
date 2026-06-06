"""RF-DETR seg-xxlarge adapter — cùng interface detect() với YoloeDetector.

Chỉ dùng bbox + class score, bỏ mask. id2label của model dùng COCO category_id
thật (1=person ... 90=toothbrush). MPS thiếu op -> tự fallback CPU 1 lần.
"""

import torch
from PIL import Image
from transformers import AutoImageProcessor, RfDetrForInstanceSegmentation

from src.features.analyze.domain.entities.detection import Detection
from src.features.analyze.domain.interfaces.detector import IDetector
from src.shared.utils.device import pick_device

MODEL_ID = "Roboflow/rf-detr-seg-xxlarge"


class RfDetrDetector(IDetector):
    """Loads RF-DETR once; detect() returns pixel-coordinate boxes."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.fell_back_to_cpu = False
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = (
            RfDetrForInstanceSegmentation.from_pretrained(MODEL_ID)
            .to(self.device)
            .eval()
        )
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def _detect(self, image: Image.Image, conf: float) -> list[Detection]:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=conf, target_sizes=[image.size[::-1]]  # (h, w)
        )[0]
        detections = []
        for score, label_id, box in zip(
            result["scores"], result["labels"], result["boxes"]
        ):
            x1, y1, x2, y2 = (int(v) for v in box.tolist())
            detections.append(Detection(
                label=str(self.id2label[int(label_id)]),
                confidence=float(score),
                x1=x1, y1=y1, x2=x2, y2=y2,
            ))
        return detections

    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        try:
            return self._detect(image, conf)
        except (NotImplementedError, RuntimeError) as e:
            if self.device == "cpu":
                raise
            print(f"RF-DETR: {type(e).__name__} on {self.device} -> falling back to CPU: {e}")
            self.device = "cpu"
            self.model = self.model.to("cpu")
            self.fell_back_to_cpu = True
            return self._detect(image, conf)
