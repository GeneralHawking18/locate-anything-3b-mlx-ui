"""Manual check: run YOLOE on a sample image and print detections."""

import sys

import httpx
from PIL import Image
from io import BytesIO

from src.features.analyze.ai.models.yoloe_detector import YoloeDetector

SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else SAMPLE_URL
    image = Image.open(BytesIO(httpx.get(url, follow_redirects=True).content)).convert("RGB")
    detector = YoloeDetector()
    print(f"device = {detector.device}")
    detections = detector.detect(image)
    print(f"{len(detections)} objects:")
    for d in detections:
        print(f"  {d.label:30s} {d.confidence:.2f}  ({d.x1},{d.y1})-({d.x2},{d.y2})")


if __name__ == "__main__":
    main()
