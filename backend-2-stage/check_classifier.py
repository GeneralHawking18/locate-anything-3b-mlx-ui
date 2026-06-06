"""Manual check: classify a sample image crop with CoCa zero-shot ImageNet."""

from io import BytesIO

import httpx
from PIL import Image

from src.features.analyze.ai.models.zero_shot_classifier import CocaClassifier

SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def main():
    image = Image.open(
        BytesIO(httpx.get(SAMPLE_URL, follow_redirects=True).content)
    ).convert("RGB")
    clf = CocaClassifier()
    print(f"device = {clf.device}")
    results = clf.classify([image], top_k=3)
    for entry in results[0]:
        print(f"  {entry['label']:40s} {entry['score']:.3f}")


if __name__ == "__main__":
    main()
