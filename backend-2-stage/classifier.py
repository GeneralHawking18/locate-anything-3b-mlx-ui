"""Stage 2: CoCa ViT-L-14 zero-shot ImageNet-1k classification."""

from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from open_clip import (
    IMAGENET_CLASSNAMES,
    OPENAI_IMAGENET_TEMPLATES,
    build_zero_shot_classifier,
)
from PIL import Image

MODEL_NAME = "coca_ViT-L-14"
PRETRAINED = "laion2b_s13b_b90k"
CACHE_FILE = Path(__file__).parent / "imagenet_text_embeddings.pt"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class CocaClassifier:
    """Loads CoCa once; classify() returns top-k ImageNet labels per crop.

    Text embeddings for the 1000 ImageNet classes are built once
    (~1-3 min on MPS) and cached to CACHE_FILE for instant reload.
    """

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.classifier = self._load_or_build_text_embeddings()  # (dim, 1000)

    def _load_or_build_text_embeddings(self) -> torch.Tensor:
        if CACHE_FILE.exists():
            return torch.load(CACHE_FILE, map_location=self.device, weights_only=True)
        print("Building ImageNet text embeddings (one-time, ~1-3 min)...")
        with torch.no_grad():
            clf = build_zero_shot_classifier(
                self.model,
                tokenizer=self.tokenizer,
                classnames=IMAGENET_CLASSNAMES,
                templates=OPENAI_IMAGENET_TEMPLATES,
                device=self.device,
                use_tqdm=True,
            )
        torch.save(clf.cpu(), CACHE_FILE)
        return clf.to(self.device)

    @torch.no_grad()
    def classify(self, crops: list[Image.Image], top_k: int = 3) -> list[list[dict]]:
        """Batch-classify crops. Returns, per crop, top_k of
        {"label": str, "score": float} sorted by score desc."""
        if not crops:
            return []
        batch = torch.stack([self.preprocess(c) for c in crops]).to(self.device)
        features = self.model.encode_image(batch)
        features = F.normalize(features, dim=-1)
        probs = (100.0 * features @ self.classifier).softmax(dim=-1)
        scores, indices = probs.topk(top_k, dim=-1)
        return [
            [
                {"label": IMAGENET_CLASSNAMES[int(i)], "score": round(float(s), 4)}
                for s, i in zip(score_row, index_row)
            ]
            for score_row, index_row in zip(scores.cpu(), indices.cpu())
        ]
