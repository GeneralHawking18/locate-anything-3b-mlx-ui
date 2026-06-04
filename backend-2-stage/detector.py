"""Stage 1: YOLOE-26X prompt-free object detection."""

from dataclasses import dataclass

import torch
from PIL import Image
from ultralytics import YOLOE

WEIGHTS = "yoloe-26x-seg-pf.pt"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class YoloeDetector:
    """Loads YOLOE-26X-PF once; detect() returns pixel-coordinate boxes."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.model = YOLOE(WEIGHTS)

    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        result = self.model.predict(
            image, conf=conf, device=self.device, verbose=False
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        names = result.names
        detections = []
        for box, score, cls_id in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(int),
        ):
            x1, y1, x2, y2 = (int(v) for v in box)
            detections.append(Detection(
                label=str(names[int(cls_id)]),
                confidence=float(score),
                x1=x1, y1=y1, x2=x2, y2=y2,
            ))
        return detections
