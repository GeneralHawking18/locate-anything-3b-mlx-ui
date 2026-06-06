"""End-to-end pipeline check without HTTP: detect -> crop -> classify.

Usage: uv run python scripts/check_pipeline.py [image_url]
"""

import sys
from io import BytesIO

import httpx
from PIL import Image

from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)
from src.features.analyze.ai.models.zero_shot_classifier import CocaClassifier
from src.features.analyze.ai.models.yoloe_detector import YoloeDetector

SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else SAMPLE_URL
    image = Image.open(
        BytesIO(httpx.get(url, follow_redirects=True).content)
    ).convert("RGB")

    detector = YoloeDetector()
    classifier = CocaClassifier()
    print(f"device = {detector.device}")

    detections = detector.detect(image)
    img_w, img_h = image.size

    kept, crops = [], []
    for det in detections:
        if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
            continue
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2, img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))

    labels_per_crop = classifier.classify(crops, top_k=3)

    print(f"{len(kept)} objects:")
    for det, labels in zip(kept, labels_per_crop):
        tops = ", ".join(f"{e['label']} {e['score']:.2f}" for e in labels)
        print(f"  [{det.label} {det.confidence:.2f}] -> {tops}")

    assert len(kept) > 0, "Expected at least one detection on the sample image"
    assert all(len(l) == 3 for l in labels_per_crop), "Expected top-3 per crop"
    print("PIPELINE OK")


if __name__ == "__main__":
    main()
