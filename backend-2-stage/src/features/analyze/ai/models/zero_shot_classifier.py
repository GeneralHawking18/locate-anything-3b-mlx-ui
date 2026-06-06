"""Stage 2: zero-shot classification against a label set (CoCa or SigLIP).

Models (registry key -> open_clip name + pretrained tag):
  - "coca":   coca_ViT-L-14 / laion2b_s13b_b90k (2.5GB, 224px) — app default
  - "siglip": ViT-SO400M-14-SigLIP-384 / webli (3.5GB, 384px)

Supported label sets:
  - "imagenet": 1000 ImageNet-1k classes (fine-grained animals/objects)
  - "lvis":     1203 LVIS v1 classes (everyday objects incl. person)
  - "coco":     80 COCO classes (benchmark ground-truth label space)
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

from src.core.config import settings
from src.features.analyze.domain.interfaces.classifier import IClassifier
from src.shared.utils.device import pick_device

# registry: model key -> (open_clip model name, pretrained tag)
MODELS = {
    "coca": ("coca_ViT-L-14", "laion2b_s13b_b90k"),
    "siglip": ("ViT-SO400M-14-SigLIP-384", "webli"),
}

# weights tải sẵn bằng scripts/download_siglip.sh; nếu không có thì hub tự tải
LOCAL_WEIGHTS = {
    "siglip": settings.weights_dir / "siglip" / "open_clip_model.safetensors",
}

LABEL_FILES = {
    "lvis": settings.labels_dir / "lvis_classes.txt",
    "coco": settings.labels_dir / "coco_classes.txt",
}
LABEL_SETS = ("imagenet", "lvis", "coco")

# 2 cache cũ của coca giữ nguyên tên file để không phải build lại
_LEGACY_CACHE_NAMES = {
    ("coca", "imagenet"): "imagenet_text_embeddings.pt",
    ("coca", "lvis"): "lvis_text_embeddings.pt",
}


def cache_path(model_key: str, label_set: str) -> Path:
    name = _LEGACY_CACHE_NAMES.get(
        (model_key, label_set), f"text_embeddings_{model_key}_{label_set}.pt"
    )
    return settings.embeddings_dir / name


def resolve_pretrained(model_key: str) -> str:
    """Checkpoint local nếu đã tải sẵn, ngược lại trả tag để open_clip tự tải."""
    local = LOCAL_WEIGHTS.get(model_key)
    if local is not None and local.exists():
        return str(local)
    return MODELS[model_key][1]


def load_classnames(label_set: str) -> list[str]:
    if label_set == "imagenet":
        return list(IMAGENET_CLASSNAMES)
    if label_set in LABEL_FILES:
        return [
            line.strip()
            for line in LABEL_FILES[label_set].read_text().splitlines()
            if line.strip()
        ]
    raise ValueError(f"Unknown label set: {label_set!r} (use {LABEL_SETS})")


class ZeroShotClassifier(IClassifier):
    """Loads one open_clip model; classify() returns top-k labels per crop.

    Text embeddings per model x label set are built once (~1-5 min on MPS)
    and cached to a .pt file for instant reload.
    """

    def __init__(self, model_key: str = "coca", device: str | None = None,
                 label_sets: tuple[str, ...] = ("imagenet",)):
        if model_key not in MODELS:
            raise ValueError(f"Unknown model: {model_key!r} (use {list(MODELS)})")
        self.model_key = model_key
        self.device = device or pick_device()
        model_name = MODELS[model_key][0]
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=resolve_pretrained(model_key)
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.default_label_set = label_sets[0]
        self.classnames: dict[str, list[str]] = {}
        self.heads: dict[str, torch.Tensor] = {}  # label set -> (dim, n_classes)
        for name in label_sets:
            self.classnames[name] = load_classnames(name)
            self.heads[name] = self._load_or_build_text_embeddings(name)

    def _load_or_build_text_embeddings(self, label_set: str) -> torch.Tensor:
        cache_file = cache_path(self.model_key, label_set)
        if cache_file.exists():
            return torch.load(cache_file, map_location=self.device, weights_only=True)
        n = len(self.classnames[label_set])
        print(f"Building {self.model_key}/{label_set} text embeddings "
              f"({n} classes, one-time)...")
        with torch.no_grad():
            clf = build_zero_shot_classifier(
                self.model,
                tokenizer=self.tokenizer,
                classnames=self.classnames[label_set],
                templates=OPENAI_IMAGENET_TEMPLATES,
                device=self.device,
                use_tqdm=True,
            )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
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
        # CLIP-style softmax(100*sim) for all models (incl. SigLIP) so scores
        # share one scale; top-k ranking is unaffected (monotonic transform).
        probs = (100.0 * features @ head).softmax(dim=-1)
        scores, indices = probs.topk(top_k, dim=-1)
        return [
            [
                {"label": names[int(i)], "score": round(float(s), 4)}
                for s, i in zip(score_row, index_row)
            ]
            for score_row, index_row in zip(scores.cpu(), indices.cpu())
        ]


# Alias tương thích ngược: src/main.py (qua DI) / scripts/check_pipeline.py /
# scripts/check_classifier.py gọi CocaClassifier(...) — model_key mặc định "coca".
CocaClassifier = ZeroShotClassifier
