"""Stage 2: CoCa ViT-L-14 zero-shot classification against a label set.

Supported label sets:
  - "imagenet": 1000 ImageNet-1k classes (fine-grained animals/objects)
  - "lvis":     1203 LVIS v1 classes (everyday objects incl. person)
"""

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
LVIS_CLASSNAMES_FILE = Path(__file__).parent / "lvis_classes.txt"

# label set -> cache file ("imagenet" keeps its legacy name for existing caches)
CACHE_FILES = {
    "imagenet": Path(__file__).parent / "imagenet_text_embeddings.pt",
    "lvis": Path(__file__).parent / "lvis_text_embeddings.pt",
}


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_classnames(label_set: str) -> list[str]:
    if label_set == "imagenet":
        return list(IMAGENET_CLASSNAMES)
    if label_set == "lvis":
        return [
            line.strip()
            for line in LVIS_CLASSNAMES_FILE.read_text().splitlines()
            if line.strip()
        ]
    raise ValueError(f"Unknown label set: {label_set!r} (use {list(CACHE_FILES)})")


class CocaClassifier:
    """Loads CoCa once; classify() returns top-k labels per crop.

    Text embeddings per label set are built once (~1-5 min on MPS)
    and cached to a .pt file for instant reload.
    """

    def __init__(self, device: str | None = None,
                 label_sets: tuple[str, ...] = ("imagenet",)):
        self.device = device or pick_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.default_label_set = label_sets[0]
        self.classnames: dict[str, list[str]] = {}
        self.heads: dict[str, torch.Tensor] = {}  # label set -> (dim, n_classes)
        for name in label_sets:
            self.classnames[name] = load_classnames(name)
            self.heads[name] = self._load_or_build_text_embeddings(name)

    def _load_or_build_text_embeddings(self, label_set: str) -> torch.Tensor:
        cache_file = CACHE_FILES[label_set]
        if cache_file.exists():
            return torch.load(cache_file, map_location=self.device, weights_only=True)
        n = len(self.classnames[label_set])
        print(f"Building {label_set} text embeddings ({n} classes, one-time, ~1-5 min)...")
        with torch.no_grad():
            clf = build_zero_shot_classifier(
                self.model,
                tokenizer=self.tokenizer,
                classnames=self.classnames[label_set],
                templates=OPENAI_IMAGENET_TEMPLATES,
                device=self.device,
                use_tqdm=True,
            )
        torch.save(clf.cpu(), cache_file)
        return clf.to(self.device)

    @torch.no_grad()
    def classify(self, crops: list[Image.Image], top_k: int = 3,
                 label_set: str | None = None) -> list[list[dict]]:
        """Batch-classify crops. Returns, per crop, top_k of
        {"label": str, "score": float} sorted by score desc."""
        if not crops:
            return []
        label_set = label_set or self.default_label_set
        head = self.heads[label_set]
        names = self.classnames[label_set]
        batch = torch.stack([self.preprocess(c) for c in crops]).to(self.device)
        features = self.model.encode_image(batch)
        features = F.normalize(features, dim=-1)
        probs = (100.0 * features @ head).softmax(dim=-1)
        scores, indices = probs.topk(top_k, dim=-1)
        return [
            [
                {"label": names[int(i)], "score": round(float(s), 4)}
                for s, i in zip(score_row, index_row)
            ]
            for score_row, index_row in zip(scores.cpu(), indices.cpu())
        ]
