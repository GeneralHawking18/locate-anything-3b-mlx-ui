# Benchmark 2 Detector × 2 Classifier trên COCO val2017 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Benchmark end-to-end 5 dòng (YOLOE/RF-DETR × CoCa/SigLIP + RF-DETR tham chiếu) trên COCO val2017, xuất REPORT.md xếp hạng mAP + GT-crop accuracy + latency/RAM.

**Architecture:** Tổng quát hoá `classifier.py` thành `ZeroShotClassifier` (registry coca/siglip, thêm label set "coco"); thêm adapter RF-DETR cùng interface với `YoloeDetector`; `run_benchmark.py` chạy mỗi dòng trong **subprocess riêng** (cô lập crash, đo peak RSS sạch, giải phóng model tự động), merge thành `metrics.json`; `report.py` sinh REPORT.md.

**Tech Stack:** Python 3.10+/uv, open_clip (CoCa, SigLIP), ultralytics (YOLOE), transformers ≥5.8.0 (`RfDetrForInstanceSegmentation`), pycocotools, pytest.

**Spec:** `docs/superpowers/specs/2026-06-05-benchmark-design.md`

**Facts đã xác minh trước (đừng tra lại):**
- `Roboflow/rf-detr-seg-xxlarge` trên HF: architecture `RfDetrForInstanceSegmentation`, processor `RfDetrImageProcessor`, có từ transformers **v5.8.0**. `config.id2label` có 91 entries với key = **COCO category_id thật** (1=person … 90=toothbrush, có gap, 0='N/A').
- `RfDetrImageProcessor.post_process_object_detection(outputs, threshold, target_sizes=[(h,w)])` trả `[{"scores", "labels", "boxes"}]`, boxes xyxy pixel.
- open_clip nhận `pretrained` là tag (`"webli"`) **hoặc đường dẫn file checkpoint local**. Repo `timm/ViT-SO400M-14-SigLIP-384` có `open_clip_model.safetensors` (~3.5GB) và `tokenizer.json` (không cần sentencepiece).
- `pycocotools` `COCO.loadRes()` nhận trực tiếp list[dict].
- `ru_maxrss` trên macOS là **bytes** (Linux là KB).

**Quy ước chạy lệnh:** mọi lệnh chạy từ `backend-2-stage/` (uv project ở đó). Module benchmark chạy dạng `uv run python -m benchmark.<module>` để import được cả `classifier`/`detector`/`boxes` (root) lẫn `benchmark.*`. Pytest chạy được nhờ `conftest.py` (rỗng) ở root đưa root vào `sys.path`.

---

## File Structure

```
backend-2-stage/
├── pyproject.toml              # sửa: + pycocotools, transformers>=5.8.0
├── .gitignore                  # sửa: + models/, benchmark/data/, predictions/fragments
├── classifier.py               # sửa: ZeroShotClassifier + registry + label set "coco"
├── coco_classes.txt            # MỚI: 80 tên class COCO theo thứ tự category_id
├── models/                     # MỚI (gitignored): weights SigLIP tải bằng aria2c
├── tests/
│   ├── test_boxes.py           # đã có, không đụng
│   ├── test_coco_categories.py # MỚI
│   ├── test_classifier_config.py # MỚI (phần thuần logic, không load model)
│   ├── test_run_benchmark.py   # MỚI (helpers thuần)
│   └── test_report.py          # MỚI (build_report thuần)
└── benchmark/
    ├── __init__.py             # MỚI (rỗng — để chạy python -m benchmark.*)
    ├── coco_categories.py      # MỚI: CATEGORY_IDS, NAME_TO_CATEGORY_ID
    ├── download_siglip.sh      # MỚI: aria2c 16 luồng tải SigLIP (tuỳ chọn, có fallback hub)
    ├── download_coco.py        # MỚI: tải N ảnh + annotations (idempotent)
    ├── detector_rfdetr.py      # MỚI: adapter RF-DETR, interface = YoloeDetector
    ├── run_benchmark.py        # MỚI: parent/child CLI, mAP, GT-crop, latency, RSS
    ├── report.py               # MỚI: metrics.json -> REPORT.md
    ├── data/                   # gitignored: val2017/ + instances_val2017.json
    └── results/                # predictions_*.json + metrics_*.json gitignored;
                                # metrics.json + REPORT.md được commit
```

---

### Task 1: Dependencies + scaffold benchmark package

**Files:**
- Modify: `backend-2-stage/pyproject.toml`
- Modify: `backend-2-stage/.gitignore`
- Create: `backend-2-stage/benchmark/__init__.py`

- [ ] **Step 1: Thêm deps bằng uv**

```bash
cd backend-2-stage
uv add pycocotools "transformers>=5.8.0"
```

Expected: uv resolve + cài thành công, `pyproject.toml` có 2 dòng mới trong `dependencies`.

- [ ] **Step 2: Verify import**

```bash
uv run python -c "import pycocotools, transformers; print(transformers.__version__)"
```

Expected: in ra version `>= 5.8.0`, không lỗi.

- [ ] **Step 3: Tạo package benchmark + cập nhật .gitignore**

Tạo file rỗng `benchmark/__init__.py`:

```python
```

Sửa `.gitignore` thành:

```
__pycache__/
*.pt
.venv/
dist/
*.egg-info/
.pytest_cache/
models/
benchmark/data/
benchmark/results/predictions_*.json
benchmark/results/metrics_*.json
```

(Lưu ý: `metrics_*.json` KHÔNG match `metrics.json` — file merge cuối và REPORT.md vẫn commit được. `*.pt` sẵn có đã cover cache text embeddings mới.)

- [ ] **Step 4: Chạy test hiện có để chắc không vỡ gì**

```bash
uv run pytest tests/ -v
```

Expected: 4 test trong `test_boxes.py` PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock .gitignore benchmark/__init__.py
git commit -m "chore(benchmark): add pycocotools + transformers deps, scaffold benchmark package"
```

---

### Task 2: coco_classes.txt + mapping category_id ↔ index (TDD)

**Files:**
- Create: `backend-2-stage/coco_classes.txt`
- Create: `backend-2-stage/benchmark/coco_categories.py`
- Test: `backend-2-stage/tests/test_coco_categories.py`

- [ ] **Step 1: Viết failing test**

Tạo `tests/test_coco_categories.py`:

```python
from benchmark.coco_categories import (
    CATEGORY_ID_TO_INDEX,
    CATEGORY_IDS,
    NAME_TO_CATEGORY_ID,
    NAMES,
)


def test_exactly_80_classes():
    assert len(NAMES) == 80
    assert len(CATEGORY_IDS) == 80
    assert len(set(NAMES)) == 80  # không trùng tên


def test_category_ids_ascending_with_official_gaps():
    assert CATEGORY_IDS == sorted(CATEGORY_IDS)
    assert CATEGORY_IDS[0] == 1 and CATEGORY_IDS[-1] == 90
    # các id bị COCO bỏ trống không được xuất hiện
    for missing in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83):
        assert missing not in CATEGORY_IDS


def test_known_name_to_category_id_mappings():
    assert NAME_TO_CATEGORY_ID["person"] == 1
    assert NAME_TO_CATEGORY_ID["stop sign"] == 13   # sau gap 12
    assert NAME_TO_CATEGORY_ID["bottle"] == 44
    assert NAME_TO_CATEGORY_ID["dining table"] == 67
    assert NAME_TO_CATEGORY_ID["toothbrush"] == 90


def test_category_id_to_index_roundtrip():
    assert CATEGORY_ID_TO_INDEX[1] == 0
    assert CATEGORY_ID_TO_INDEX[90] == 79
    for idx, cid in enumerate(CATEGORY_IDS):
        assert CATEGORY_ID_TO_INDEX[cid] == idx
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**

```bash
uv run pytest tests/test_coco_categories.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.coco_categories'`.

- [ ] **Step 3: Tạo `coco_classes.txt`** (80 dòng, đúng thứ tự category_id tăng dần — copy nguyên văn):

```
person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush
```

- [ ] **Step 4: Tạo `benchmark/coco_categories.py`**

```python
"""COCO 80-class mapping: index trong coco_classes.txt <-> category_id chính thức.

COCO dùng 91 id (1..90) nhưng chỉ 80 class thật — các id 12, 26, 29, 30, 45,
66, 68, 69, 71, 83 bị bỏ trống. CATEGORY_IDS liệt kê 80 id thật theo thứ tự
tăng dần, khớp từng dòng của coco_classes.txt.
"""

from pathlib import Path

COCO_CLASSES_FILE = Path(__file__).parent.parent / "coco_classes.txt"

CATEGORY_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

NAMES = [
    line.strip()
    for line in COCO_CLASSES_FILE.read_text().splitlines()
    if line.strip()
]

NAME_TO_CATEGORY_ID = dict(zip(NAMES, CATEGORY_IDS))
CATEGORY_ID_TO_INDEX = {cid: i for i, cid in enumerate(CATEGORY_IDS)}
```

- [ ] **Step 5: Chạy test, xác nhận PASS**

```bash
uv run pytest tests/test_coco_categories.py -v
```

Expected: 4 test PASS.

- [ ] **Step 6: Commit**

```bash
git add coco_classes.txt benchmark/coco_categories.py tests/test_coco_categories.py
git commit -m "feat(benchmark): COCO 80-class label file + category_id mapping"
```

---

### Task 3: Tổng quát hoá classifier.py → ZeroShotClassifier (TDD phần thuần)

**Files:**
- Modify: `backend-2-stage/classifier.py` (viết lại — toàn bộ nội dung mới ở Step 3)
- Test: `backend-2-stage/tests/test_classifier_config.py`

Ràng buộc tương thích: `app.py` gọi `CocaClassifier(label_sets=("imagenet", "lvis"))`; `test_pipeline.py` và `check_classifier.py` gọi `CocaClassifier()` — tất cả phải chạy nguyên, và 2 file cache cũ (`imagenet_text_embeddings.pt`, `lvis_text_embeddings.pt`) phải được dùng lại, không build lại.

- [ ] **Step 1: Viết failing test**

Tạo `tests/test_classifier_config.py` (chỉ test phần thuần logic — không load model):

```python
import pytest

from classifier import MODELS, cache_path, load_classnames, resolve_pretrained


def test_legacy_coca_caches_keep_old_filenames():
    assert cache_path("coca", "imagenet").name == "imagenet_text_embeddings.pt"
    assert cache_path("coca", "lvis").name == "lvis_text_embeddings.pt"


def test_new_caches_are_namespaced_by_model_and_label_set():
    assert cache_path("coca", "coco").name == "text_embeddings_coca_coco.pt"
    assert cache_path("siglip", "coco").name == "text_embeddings_siglip_coco.pt"
    assert cache_path("siglip", "imagenet").name == "text_embeddings_siglip_imagenet.pt"


def test_model_registry_has_coca_and_siglip():
    assert MODELS["coca"] == ("coca_ViT-L-14", "laion2b_s13b_b90k")
    assert MODELS["siglip"] == ("ViT-SO400M-14-SigLIP-384", "webli")


def test_coco_label_set_loads_80_names_in_order():
    names = load_classnames("coco")
    assert len(names) == 80
    assert names[0] == "person"
    assert names[-1] == "toothbrush"


def test_unknown_label_set_raises():
    with pytest.raises(ValueError):
        load_classnames("openimages")


def test_resolve_pretrained_falls_back_to_hub_tag():
    # khi chưa tải weights local, phải trả về tag của open_clip
    result = resolve_pretrained("coca")
    assert result == "laion2b_s13b_b90k"
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**

```bash
uv run pytest tests/test_classifier_config.py -v
```

Expected: FAIL — `ImportError: cannot import name 'MODELS' from 'classifier'`.

- [ ] **Step 3: Viết lại `classifier.py`** (toàn bộ file):

```python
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

_DIR = Path(__file__).parent

# registry: model key -> (open_clip model name, pretrained tag)
MODELS = {
    "coca": ("coca_ViT-L-14", "laion2b_s13b_b90k"),
    "siglip": ("ViT-SO400M-14-SigLIP-384", "webli"),
}

# weights tải sẵn bằng benchmark/download_siglip.sh; nếu không có thì hub tự tải
LOCAL_WEIGHTS = {
    "siglip": _DIR / "models" / "siglip" / "open_clip_model.safetensors",
}

LABEL_FILES = {
    "lvis": _DIR / "lvis_classes.txt",
    "coco": _DIR / "coco_classes.txt",
}
LABEL_SETS = ("imagenet", "lvis", "coco")

# 2 cache cũ của coca giữ nguyên tên file để không phải build lại
_LEGACY_CACHE_NAMES = {
    ("coca", "imagenet"): "imagenet_text_embeddings.pt",
    ("coca", "lvis"): "lvis_text_embeddings.pt",
}


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cache_path(model_key: str, label_set: str) -> Path:
    name = _LEGACY_CACHE_NAMES.get(
        (model_key, label_set), f"text_embeddings_{model_key}_{label_set}.pt"
    )
    return _DIR / name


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


class ZeroShotClassifier:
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


# Alias tương thích ngược: app.py / test_pipeline.py / check_classifier.py
# gọi CocaClassifier(...) — model_key mặc định "coca" nên hành vi y nguyên.
CocaClassifier = ZeroShotClassifier
```

(Lưu ý: `classify()` giữ nguyên 100% — cùng công thức `softmax(100 × sim)` cho cả hai model để so sánh cùng thang đo; top-k ranking không phụ thuộc temperature.)

- [ ] **Step 4: Chạy test, xác nhận PASS**

```bash
uv run pytest tests/test_classifier_config.py tests/test_coco_categories.py -v
```

Expected: tất cả PASS.

- [ ] **Step 5: Verify tương thích ngược (không load model — chỉ import + chữ ký)**

```bash
uv run python -c "
from classifier import CocaClassifier, ZeroShotClassifier
assert CocaClassifier is ZeroShotClassifier
import inspect
sig = inspect.signature(ZeroShotClassifier.__init__)
assert list(sig.parameters) == ['self', 'model_key', 'device', 'label_sets']
import app  # app.py phải import được nguyên trạng
print('BACKWARDS COMPAT OK')
"
```

Expected: `BACKWARDS COMPAT OK`.

- [ ] **Step 6: Verify pipeline cũ chạy thật (load CoCa, dùng cache cũ — KHÔNG được thấy dòng "Building")**

```bash
uv run python test_pipeline.py
```

Expected: `PIPELINE OK`, không có dòng `Building coca/imagenet ...` (chứng tỏ cache cũ được nhận).

- [ ] **Step 7: Commit**

```bash
git add classifier.py tests/test_classifier_config.py
git commit -m "feat(classifier): generalize to ZeroShotClassifier with coca/siglip registry + coco label set"
```

---

### Task 4: Script tải nhanh SigLIP (aria2c) + smoke SigLIP

**Files:**
- Create: `backend-2-stage/benchmark/download_siglip.sh`

- [ ] **Step 1: Tạo `benchmark/download_siglip.sh`**

```bash
#!/bin/bash
# Tải sẵn weights SigLIP SO400M-384 (~3.5GB) bằng aria2c 16 luồng song song
# (nhanh hơn 5-20x so với hub tải on-demand). Tuỳ chọn: nếu không chạy script
# này, classifier tự fallback tải từ HuggingFace hub (resolve_pretrained).
set -e
cd "$(dirname "$0")/.."   # -> backend-2-stage/

command -v aria2c >/dev/null || {
  echo "aria2c chưa cài: brew install aria2 (hoặc bỏ qua — hub sẽ tự tải)"
  exit 1
}

mkdir -p models/siglip
aria2c -x 16 -s 16 -k 1M --continue=true \
  -d models/siglip -o open_clip_model.safetensors \
  "https://huggingface.co/timm/ViT-SO400M-14-SigLIP-384/resolve/main/open_clip_model.safetensors"

echo "SigLIP weights ready: models/siglip/open_clip_model.safetensors"
```

- [ ] **Step 2: Chạy script tải (~3.5GB, vài phút tuỳ mạng)**

```bash
bash benchmark/download_siglip.sh
```

Expected: aria2c báo `(OK)` và dòng `SigLIP weights ready: ...`. Nếu máy không có aria2c và không muốn cài: bỏ qua step này — Step 3 sẽ tự tải qua hub (chậm hơn).

- [ ] **Step 3: Smoke SigLIP — load model, build cache coco embeddings, phân loại 1 ảnh**

```bash
uv run python -c "
import httpx, io
from PIL import Image
from classifier import ZeroShotClassifier, resolve_pretrained
print('pretrained =', resolve_pretrained('siglip'))
clf = ZeroShotClassifier('siglip', label_sets=('coco',))
img = Image.open(io.BytesIO(httpx.get('https://ultralytics.com/images/bus.jpg', follow_redirects=True).content)).convert('RGB')
out = clf.classify([img.crop((20, 230, 800, 750))], top_k=3, label_set='coco')
print(out[0])
assert out[0][0]['label'] == 'bus', out[0]
print('SIGLIP OK')
"
```

Expected: in `pretrained = <path .safetensors>` (hoặc `webli` nếu bỏ Step 2), dòng `Building siglip/coco text embeddings (80 classes...)` lần đầu, top-1 là `bus`, cuối cùng `SIGLIP OK`. Chạy lại lần 2 không còn dòng Building (cache `text_embeddings_siglip_coco.pt` hoạt động).

- [ ] **Step 4: Commit**

```bash
git add benchmark/download_siglip.sh
git commit -m "feat(benchmark): aria2c fast-download script for SigLIP weights"
```

---

### Task 5: download_coco.py — tải dataset (idempotent)

**Files:**
- Create: `backend-2-stage/benchmark/download_coco.py`

- [ ] **Step 1: Tạo `benchmark/download_coco.py`**

```python
"""Tải subset COCO val2017 vào benchmark/data/ (idempotent — chạy lại chỉ tải phần thiếu).

Usage: uv run python -m benchmark.download_coco [--num-images 300]
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import httpx

DATA_DIR = Path(__file__).parent / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_IN_ZIP = "annotations/instances_val2017.json"


def download_annotations() -> None:
    if ANN_FILE.exists():
        print(f"Annotations OK: {ANN_FILE}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print("Downloading annotations zip (~241MB)...")
        tmp = zip_path.with_suffix(".part")
        with httpx.stream("GET", ANN_ZIP_URL, follow_redirects=True,
                          timeout=120.0) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        tmp.rename(zip_path)
    print("Extracting instances_val2017.json...")
    with zipfile.ZipFile(zip_path) as z, z.open(ANN_IN_ZIP) as src, \
            open(ANN_FILE, "wb") as dst:
        shutil.copyfileobj(src, dst)
    zip_path.unlink()  # giải phóng 241MB sau khi đã lấy json cần dùng


def select_images(num_images: int) -> list[dict]:
    """N ảnh đầu tiên theo thứ tự image_id tăng dần (theo spec)."""
    data = json.loads(ANN_FILE.read_text())
    return sorted(data["images"], key=lambda im: im["id"])[:num_images]


def download_images(images: list[dict]) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        for im in images:
            path = IMAGES_DIR / im["file_name"]
            if path.exists():
                skipped += 1
                continue
            try:
                r = client.get(im["coco_url"])
                r.raise_for_status()
                path.write_bytes(r.content)
                done += 1
            except Exception as e:  # ảnh hỏng/timeout -> bỏ qua, benchmark sẽ log tiếp
                print(f"  FAILED {im['file_name']}: {e}")
                failed += 1
    print(f"Images: {done} downloaded, {skipped} already present, {failed} failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=300)
    args = parser.parse_args()
    download_annotations()
    download_images(select_images(args.num_images))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Chạy với 5 ảnh (tải zip 241MB lần đầu)**

```bash
uv run python -m benchmark.download_coco --num-images 5
```

Expected: tải zip → extract → 5 ảnh; kết thúc `Images: 5 downloaded, 0 already present, 0 failed`. Kiểm tra:

```bash
ls benchmark/data/val2017/ | head; du -h benchmark/data/instances_val2017.json
```

Expected: 5 file `.jpg` tên dạng `000000000139.jpg`; json ~45-50MB; zip đã bị xoá.

- [ ] **Step 3: Chạy lại để verify idempotent**

```bash
uv run python -m benchmark.download_coco --num-images 5
```

Expected: `Annotations OK: ...` và `Images: 0 downloaded, 5 already present, 0 failed` — không tải lại gì.

- [ ] **Step 4: Commit**

```bash
git add benchmark/download_coco.py
git commit -m "feat(benchmark): idempotent COCO val2017 subset downloader"
```

---

### Task 6: detector_rfdetr.py — adapter RF-DETR

**Files:**
- Create: `backend-2-stage/benchmark/detector_rfdetr.py`

- [ ] **Step 1: Tạo `benchmark/detector_rfdetr.py`**

```python
"""RF-DETR seg-xxlarge adapter — cùng interface detect() với YoloeDetector.

Chỉ dùng bbox + class score, bỏ mask. id2label của model dùng COCO category_id
thật (1=person ... 90=toothbrush). MPS thiếu op -> tự fallback CPU 1 lần.
"""

import torch
from PIL import Image
from transformers import AutoImageProcessor, RfDetrForInstanceSegmentation

from detector import Detection, pick_device

MODEL_ID = "Roboflow/rf-detr-seg-xxlarge"


class RfDetrDetector:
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
        except (NotImplementedError, RuntimeError):
            if self.device == "cpu":
                raise
            print("RF-DETR: MPS op missing -> falling back to CPU")
            self.device = "cpu"
            self.model = self.model.to("cpu")
            self.fell_back_to_cpu = True
            return self._detect(image, conf)
```

- [ ] **Step 2: Smoke trên 1 ảnh val2017 đã tải (tải model ~150MB lần đầu)**

```bash
uv run python -c "
from pathlib import Path
from PIL import Image
from benchmark.detector_rfdetr import RfDetrDetector

img_path = sorted(Path('benchmark/data/val2017').glob('*.jpg'))[0]
det = RfDetrDetector()
dets = det.detect(Image.open(img_path).convert('RGB'), conf=0.5)
print(f'device={det.device} fell_back={det.fell_back_to_cpu}')
for d in dets[:5]:
    print(f'  {d.label:15s} {d.confidence:.2f}  ({d.x1},{d.y1},{d.x2},{d.y2})')
assert len(dets) > 0, 'expected at least one detection'
assert all(d.label != 'N/A' for d in dets)
print('RFDETR OK')
"
```

Expected: in device (mps hoặc cpu nếu fallback), vài detection với tên class COCO hợp lệ, `RFDETR OK`. Ảnh đầu val2017 (000000000139.jpg) là cảnh phòng có người/tivi/ghế — phải ra ít nhất 1 box.

- [ ] **Step 3: Commit**

```bash
git add benchmark/detector_rfdetr.py
git commit -m "feat(benchmark): RF-DETR adapter with YoloeDetector-compatible interface"
```

---

### Task 7: run_benchmark.py — child mode + parent mode (TDD helpers thuần)

**Files:**
- Create: `backend-2-stage/benchmark/run_benchmark.py`
- Test: `backend-2-stage/tests/test_run_benchmark.py`

- [ ] **Step 1: Viết failing test cho helpers thuần**

Tạo `tests/test_run_benchmark.py`:

```python
from PIL import Image

from benchmark.run_benchmark import (
    ALL_TASKS,
    DETECT_TASKS,
    filter_and_crop,
    to_coco_result,
)
from detector import Detection


def test_to_coco_result_converts_xyxy_to_xywh():
    det = Detection(label="person", confidence=0.8, x1=10, y1=20, x2=110, y2=220)
    r = to_coco_result(42, det, 1, 0.8 * 0.5)
    assert r == {"image_id": 42, "category_id": 1,
                 "bbox": [10, 20, 100, 200], "score": 0.4}


def test_filter_and_crop_applies_app_box_filters():
    image = Image.new("RGB", (1000, 1000))
    dets = [
        Detection("scene", 0.9, 0, 0, 1000, 1000),  # phủ >90% ảnh -> loại
        Detection("tiny", 0.9, 0, 0, 10, 10),       # <16px sau pad -> loại
        Detection("ok", 0.9, 100, 100, 300, 300),   # giữ
    ]
    kept, crops = filter_and_crop(image, dets)
    assert [d.label for d in kept] == ["ok"]
    assert crops[0].size == (240, 240)  # box 200px + pad 10% mỗi phía


def test_task_matrix_is_complete():
    # 4 combo + 1 dòng tham chiếu + 2 GT-crop = 7 task
    assert len(ALL_TASKS) == 7
    assert DETECT_TASKS["combo1"] == ("yoloe", "coca")
    assert DETECT_TASKS["combo2"] == ("yoloe", "siglip")
    assert DETECT_TASKS["combo3"] == ("rfdetr", "coca")
    assert DETECT_TASKS["combo4"] == ("rfdetr", "siglip")
    assert DETECT_TASKS["rfdetr_ref"] == ("rfdetr", None)
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**

```bash
uv run pytest tests/test_run_benchmark.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.run_benchmark'`.

- [ ] **Step 3: Tạo `benchmark/run_benchmark.py`** (toàn bộ file):

```python
"""Benchmark end-to-end: 2 detector x 2 classifier (+ RF-DETR tham chiếu) trên COCO val2017.

Parent mode (mặc định): chạy mỗi task trong 1 subprocess (cô lập crash, đo peak
RSS sạch, model tự giải phóng khi process kết thúc), merge thành results/metrics.json.
Child mode (--task X): chạy đúng 1 task, ghi results/metrics_X.json.

Usage:
  uv run python -m benchmark.run_benchmark --num-images 5    # smoke
  uv run python -m benchmark.run_benchmark                   # full 300 ảnh
  uv run python -m benchmark.run_benchmark --tasks combo1 rfdetr_ref
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

from benchmark.coco_categories import CATEGORY_IDS, NAME_TO_CATEGORY_ID
from boxes import covers_most_of_image, expand_and_clamp, is_too_small

DATA_DIR = Path(__file__).parent / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
RESULTS_DIR = Path(__file__).parent / "results"

# task -> (detector, classifier | None = dòng tham chiếu RF-DETR nguyên bản)
DETECT_TASKS = {
    "combo1": ("yoloe", "coca"),
    "combo2": ("yoloe", "siglip"),
    "combo3": ("rfdetr", "coca"),
    "combo4": ("rfdetr", "siglip"),
    "rfdetr_ref": ("rfdetr", None),
}
GTCROP_TASKS = {"gtcrop_coca": "coca", "gtcrop_siglip": "siglip"}
ALL_TASKS = [*DETECT_TASKS, *GTCROP_TASKS]


def to_coco_result(img_id: int, det, category_id: int, score: float) -> dict:
    """COCO results format: bbox là [x, y, width, height] pixel."""
    return {
        "image_id": img_id,
        "category_id": category_id,
        "bbox": [det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1],
        "score": round(float(score), 5),
    }


def filter_and_crop(image, detections):
    """Bộ lọc box của app (boxes.py): bỏ box cảnh nền, pad 10%, bỏ box nhỏ.

    Áp cho CẢ HAI detector để công bằng (ghi trong REPORT.md).
    """
    img_w, img_h = image.size
    kept, crops = [], []
    for det in detections:
        if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
            continue
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2,
                                          img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))
    return kept, crops


def open_image(coco, img_id):
    path = IMAGES_DIR / coco.imgs[img_id]["file_name"]
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:  # ảnh hỏng/thiếu -> bỏ qua, đếm vào num_images_failed
        print(f"  skip image {img_id}: {e}")
        return None


def load_coco(num_images: int):
    from pycocotools.coco import COCO
    coco = COCO(str(ANN_FILE))
    # an toàn: tên + id category trong annotations phải khớp coco_classes.txt
    assert sorted(coco.cats) == CATEGORY_IDS
    assert all(c["name"] in NAME_TO_CATEGORY_ID for c in coco.cats.values())
    return coco, sorted(coco.imgs.keys())[:num_images]


def make_detector(kind: str):
    if kind == "yoloe":
        from detector import YoloeDetector
        return YoloeDetector()
    from benchmark.detector_rfdetr import RfDetrDetector
    return RfDetrDetector()


def make_classifier(model_key: str):
    from classifier import ZeroShotClassifier
    return ZeroShotClassifier(model_key=model_key, label_sets=("coco",))


def evaluate_map(coco, predictions: list[dict], img_ids: list[int]):
    """mAP@[.5:.95] và AP50 (bbox) trên đúng các ảnh đã chạy thành công."""
    if not predictions:
        return 0.0, 0.0
    from pycocotools.cocoeval import COCOeval
    dt = coco.loadRes(predictions)
    ev = COCOeval(coco, dt, iouType="bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return round(float(ev.stats[0]), 4), round(float(ev.stats[1]), 4)


def run_detect_task(task: str, num_images: int, conf: float) -> dict:
    detector_kind, classifier_key = DETECT_TASKS[task]
    coco, img_ids = load_coco(num_images)
    detector = make_detector(detector_kind)
    classifier = make_classifier(classifier_key) if classifier_key else None

    predictions, ok_ids, failed = [], [], 0
    detect_s = classify_s = 0.0
    for img_id in img_ids:
        image = open_image(coco, img_id)
        if image is None:
            failed += 1
            continue
        t0 = time.perf_counter()
        detections = detector.detect(image, conf=conf)
        detect_s += time.perf_counter() - t0
        kept, crops = filter_and_crop(image, detections)
        if classifier is None:
            # dòng tham chiếu: nhãn + score gốc của RF-DETR, bỏ qua stage 2
            for det in kept:
                cat_id = NAME_TO_CATEGORY_ID.get(det.label)
                if cat_id is not None:  # phòng hờ nhãn 'N/A'
                    predictions.append(
                        to_coco_result(img_id, det, cat_id, det.confidence))
        else:
            t0 = time.perf_counter()
            labels_per_crop = classifier.classify(crops, top_k=1, label_set="coco")
            classify_s += time.perf_counter() - t0
            for det, labels in zip(kept, labels_per_crop):
                top1 = labels[0]
                # score = conf detector x prob classifier (theo spec)
                predictions.append(to_coco_result(
                    img_id, det, NAME_TO_CATEGORY_ID[top1["label"]],
                    det.confidence * top1["score"],
                ))
        ok_ids.append(img_id)

    (RESULTS_DIR / f"predictions_{task}.json").write_text(json.dumps(predictions))
    map_, ap50 = evaluate_map(coco, predictions, ok_ids)
    n_ok = len(ok_ids)
    return {
        "task": task,
        "detector": detector_kind,
        "classifier": classifier_key,
        "detector_device": detector.device,
        "detector_fell_back_to_cpu": getattr(detector, "fell_back_to_cpu", False),
        "num_images_ok": n_ok,
        "num_images_failed": failed,
        "num_predictions": len(predictions),
        "map": map_,
        "ap50": ap50,
        "detect_ms_per_image": round(1000 * detect_s / max(n_ok, 1), 1),
        "classify_ms_per_image": round(1000 * classify_s / max(n_ok, 1), 1),
    }


def run_gtcrop_task(task: str, num_images: int) -> dict:
    """Phân loại thuần trên crop ground truth -> top-1/top-5 accuracy.

    Crop xử lý y như pipeline (pad 10%, bỏ box <16px) để điều kiện đầu vào
    classifier giống lúc chạy thật; bỏ vùng iscrowd.
    """
    model_key = GTCROP_TASKS[task]
    coco, img_ids = load_coco(num_images)
    classifier = make_classifier(model_key)

    top1_hits = top5_hits = total = 0
    classify_s = 0.0
    n_ok = failed = 0
    for img_id in img_ids:
        image = open_image(coco, img_id)
        if image is None:
            failed += 1
            continue
        n_ok += 1
        img_w, img_h = image.size
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
        crops, gt_names = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = expand_and_clamp(x, y, x + w, y + h, img_w, img_h)
            if is_too_small(x1, y1, x2, y2):
                continue
            crops.append(image.crop((x1, y1, x2, y2)))
            gt_names.append(coco.cats[ann["category_id"]]["name"])
        if not crops:
            continue
        t0 = time.perf_counter()
        preds = classifier.classify(crops, top_k=5, label_set="coco")
        classify_s += time.perf_counter() - t0
        for gt, pred in zip(gt_names, preds):
            labels = [p["label"] for p in pred]
            top1_hits += labels[0] == gt
            top5_hits += gt in labels
            total += 1
    return {
        "task": task,
        "classifier": model_key,
        "classifier_device": classifier.device,
        "num_images_ok": n_ok,
        "num_images_failed": failed,
        "num_crops": total,
        "top1_acc": round(top1_hits / max(total, 1), 4),
        "top5_acc": round(top5_hits / max(total, 1), 4),
        "classify_ms_per_image": round(1000 * classify_s / max(n_ok, 1), 1),
    }


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss: bytes trên macOS, KB trên Linux
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)


def run_child(task: str, num_images: int, conf: float) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    if task in DETECT_TASKS:
        metrics = run_detect_task(task, num_images, conf)
    else:
        metrics = run_gtcrop_task(task, num_images)
    metrics["peak_rss_mb"] = peak_rss_mb()
    (RESULTS_DIR / f"metrics_{task}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def run_parent(tasks: list[str], num_images: int, conf: float) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    merged = {"num_images_requested": num_images, "conf": conf, "tasks": {}}
    for task in tasks:
        print(f"\n=== {task} ===")
        frag = RESULTS_DIR / f"metrics_{task}.json"
        frag.unlink(missing_ok=True)  # không bao giờ dùng lại fragment cũ
        proc = subprocess.run(
            [sys.executable, "-m", "benchmark.run_benchmark", "--task", task,
             "--num-images", str(num_images), "--conf", str(conf)],
            cwd=Path(__file__).parent.parent,
        )
        if proc.returncode == 0 and frag.exists():
            merged["tasks"][task] = json.loads(frag.read_text())
        else:
            # combo crash -> ghi lỗi, các combo khác vẫn chạy tiếp (theo spec)
            merged["tasks"][task] = {
                "task": task, "error": f"subprocess exit code {proc.returncode}"}
        # ghi sau MỖI task để giữ kết quả nếu parent bị ngắt giữa chừng
        (RESULTS_DIR / "metrics.json").write_text(json.dumps(merged, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-images", type=int, default=300)
    parser.add_argument("--conf", type=float, default=0.25,
                        help="ngưỡng conf detector (điểm vận hành của app)")
    parser.add_argument("--task", choices=ALL_TASKS,
                        help="child mode: chạy đúng 1 task")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS,
                        default=ALL_TASKS, help="parent mode: subset task")
    args = parser.parse_args()
    if not ANN_FILE.exists():
        sys.exit("Thiếu data. Chạy: uv run python -m benchmark.download_coco")
    if args.task:
        run_child(args.task, args.num_images, args.conf)
    else:
        run_parent(args.tasks, args.num_images, args.conf)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Chạy unit test, xác nhận PASS**

```bash
uv run pytest tests/test_run_benchmark.py -v
```

Expected: 3 test PASS.

- [ ] **Step 5: Smoke child mode — 1 task nhanh nhất (combo1, 3 ảnh)**

```bash
uv run python -m benchmark.run_benchmark --task combo1 --num-images 3
```

Expected: pycocotools load annotations, YOLOE + CoCa chạy 3 ảnh, in bảng COCOeval rồi JSON metrics có các key `map`, `ap50`, `detect_ms_per_image`, `classify_ms_per_image`, `peak_rss_mb`; file `benchmark/results/metrics_combo1.json` và `predictions_combo1.json` tồn tại. (mAP trên 3 ảnh sẽ thấp/nhiễu — chỉ cần chạy không lỗi.)

- [ ] **Step 6: Smoke child mode — dòng tham chiếu và GT-crop (3 ảnh)**

```bash
uv run python -m benchmark.run_benchmark --task rfdetr_ref --num-images 3
uv run python -m benchmark.run_benchmark --task gtcrop_coca --num-images 3
```

Expected: cả hai chạy hết, ghi `metrics_rfdetr_ref.json` (có `map` > 0 — RF-DETR train trên COCO nên 3 ảnh vẫn thường ra điểm) và `metrics_gtcrop_coca.json` (có `top1_acc`, `top5_acc`, `num_crops` > 0).

- [ ] **Step 7: Smoke parent mode với subset 2 task — verify merge + crash containment**

```bash
uv run python -m benchmark.run_benchmark --tasks combo1 gtcrop_coca --num-images 3
uv run python -c "
import json
m = json.load(open('benchmark/results/metrics.json'))
assert set(m['tasks']) == {'combo1', 'gtcrop_coca'}
assert 'error' not in m['tasks']['combo1']
print('PARENT MERGE OK')
"
```

Expected: `PARENT MERGE OK`.

- [ ] **Step 8: Commit**

```bash
git add benchmark/run_benchmark.py tests/test_run_benchmark.py
git commit -m "feat(benchmark): benchmark runner with subprocess isolation, mAP, GT-crop accuracy, latency/RSS"
```

---

### Task 8: report.py — sinh REPORT.md (TDD)

**Files:**
- Create: `backend-2-stage/benchmark/report.py`
- Test: `backend-2-stage/tests/test_report.py`

- [ ] **Step 1: Viết failing test**

Tạo `tests/test_report.py`:

```python
from benchmark.report import build_report

FIXTURE = {
    "num_images_requested": 300,
    "conf": 0.25,
    "tasks": {
        "combo1": {
            "task": "combo1", "detector": "yoloe", "classifier": "coca",
            "detector_device": "mps", "detector_fell_back_to_cpu": False,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1500, "map": 0.21, "ap50": 0.35,
            "detect_ms_per_image": 120.0, "classify_ms_per_image": 80.0,
            "peak_rss_mb": 4100.0,
        },
        "combo2": {
            "task": "combo2", "detector": "yoloe", "classifier": "siglip",
            "detector_device": "mps", "detector_fell_back_to_cpu": False,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1500, "map": 0.25, "ap50": 0.40,
            "detect_ms_per_image": 120.0, "classify_ms_per_image": 150.0,
            "peak_rss_mb": 6200.0,
        },
        "combo3": {"task": "combo3", "error": "subprocess exit code 1"},
        "combo4": {"task": "combo4", "error": "subprocess exit code 1"},
        "rfdetr_ref": {
            "task": "rfdetr_ref", "detector": "rfdetr", "classifier": None,
            "detector_device": "cpu", "detector_fell_back_to_cpu": True,
            "num_images_ok": 298, "num_images_failed": 2,
            "num_predictions": 1400, "map": 0.45, "ap50": 0.62,
            "detect_ms_per_image": 900.0, "classify_ms_per_image": 0.0,
            "peak_rss_mb": 3000.0,
        },
        "gtcrop_coca": {
            "task": "gtcrop_coca", "classifier": "coca",
            "classifier_device": "mps", "num_images_ok": 298,
            "num_images_failed": 2, "num_crops": 2100,
            "top1_acc": 0.61, "top5_acc": 0.88,
            "classify_ms_per_image": 70.0, "peak_rss_mb": 3900.0,
        },
        "gtcrop_siglip": {
            "task": "gtcrop_siglip", "classifier": "siglip",
            "classifier_device": "mps", "num_images_ok": 298,
            "num_images_failed": 2, "num_crops": 2100,
            "top1_acc": 0.72, "top5_acc": 0.94,
            "classify_ms_per_image": 140.0, "peak_rss_mb": 6000.0,
        },
    },
}


def test_ranking_sorted_by_map_desc():
    report = build_report(FIXTURE)
    # rfdetr_ref (0.45) phải đứng trên combo2 (0.25), combo2 trên combo1 (0.21)
    pos_ref = report.index("RF-DETR seg-xxlarge raw")
    pos_c2 = report.index("YOLOE-26X + SigLIP")
    pos_c1 = report.index("YOLOE-26X + CoCa")
    assert pos_ref < pos_c2 < pos_c1


def test_failed_combos_appear_with_error():
    report = build_report(FIXTURE)
    assert report.count("subprocess exit code 1") == 2


def test_gtcrop_table_and_fairness_notes_present():
    report = build_report(FIXTURE)
    assert "61.00%" in report          # top-1 coca
    assert "94.00%" in report          # top-5 siglip
    assert "Ghi chú công bằng" in report
    assert "lợi thế sân nhà" in report
    assert "CPU fallback" in report    # rfdetr_ref chạy cpu


def test_image_counts_reported():
    report = build_report(FIXTURE)
    assert "300" in report   # số ảnh yêu cầu
    assert "298" in report   # số ảnh chạy thành công
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**

```bash
uv run pytest tests/test_report.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.report'`.

- [ ] **Step 3: Tạo `benchmark/report.py`**

```python
"""Sinh benchmark/results/REPORT.md từ metrics.json.

Usage: uv run python -m benchmark.report
"""

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

PIPELINE_NAMES = {
    "combo1": "YOLOE-26X + CoCa ViT-L-14 (baseline)",
    "combo2": "YOLOE-26X + SigLIP SO400M-384",
    "combo3": "RF-DETR seg-xxlarge + CoCa ViT-L-14",
    "combo4": "RF-DETR seg-xxlarge + SigLIP SO400M-384",
    "rfdetr_ref": "RF-DETR seg-xxlarge raw (bỏ stage 2 — tham chiếu)",
}
CLASSIFIER_NAMES = {
    "gtcrop_coca": "CoCa ViT-L-14 (2.5GB, 224px)",
    "gtcrop_siglip": "SigLIP SO400M-384 (3.5GB, 384px)",
}

FAIRNESS_NOTES = """\
## Ghi chú công bằng

- **RF-DETR có lợi thế sân nhà**: được train trên chính COCO; YOLOE-26X là
  open-vocabulary tổng quát, không tối ưu cho 80 class COCO.
- **SigLIP SO400M nặng hơn CoCa** (~3.5GB vs 2.5GB, input 384px vs 224px) —
  đọc accuracy phải kèm cột latency + RAM.
- **Cùng bộ lọc box cho cả hai detector** (bộ lọc sẵn có của app, áp cho cả
  5 dòng kể cả dòng tham chiếu): pad 10%, bỏ box <16px, bỏ box phủ >90% ảnh.
- **mAP đo tại điểm vận hành của app** (conf detector trong cột cấu hình),
  không phải threshold thấp như eval COCO chuẩn — giá trị tuyệt đối thấp hơn
  số liệu gốc của các model là bình thường; chỉ so sánh tương đối giữa 5 dòng.
- **GT-crop accuracy** crop theo box ground truth với cùng xử lý crop của
  pipeline (pad 10%, bỏ box <16px, bỏ vùng iscrowd) — cô lập chất lượng
  phân loại khỏi chất lượng detect.
- **Peak RSS** đo bằng ru_maxrss của subprocess từng dòng (gồm cả Python
  runtime + weights + activations).
"""


def build_report(metrics: dict) -> str:
    tasks = metrics["tasks"]
    lines = [
        "# Benchmark 2 Detector × 2 Classifier — COCO val2017",
        "",
        f"- Số ảnh yêu cầu: {metrics['num_images_requested']} — "
        f"conf detector: {metrics['conf']}",
        "",
        "## Xếp hạng end-to-end (mAP, pycocotools)",
        "",
        "| # | Pipeline | mAP@[.5:.95] | AP50 | detect ms/ảnh | classify ms/ảnh "
        "| peak RSS (MB) | device | ảnh OK | ảnh lỗi |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [tasks.get(k, {"task": k, "error": "not run"}) for k in PIPELINE_NAMES]
    ok_rows = sorted((r for r in rows if "error" not in r),
                     key=lambda r: r["map"], reverse=True)
    err_rows = [r for r in rows if "error" in r]
    for i, r in enumerate(ok_rows, 1):
        dev = r["detector_device"]
        if r.get("detector_fell_back_to_cpu"):
            dev += " (CPU fallback)"
        lines.append(
            f"| {i} | {PIPELINE_NAMES[r['task']]} | {r['map']:.4f} "
            f"| {r['ap50']:.4f} | {r['detect_ms_per_image']:.0f} "
            f"| {r['classify_ms_per_image']:.0f} | {r['peak_rss_mb']:.0f} "
            f"| {dev} | {r['num_images_ok']} | {r['num_images_failed']} |")
    for r in err_rows:
        lines.append(
            f"| — | {PIPELINE_NAMES[r['task']]} | LỖI: {r['error']} "
            f"| — | — | — | — | — | — | — |")

    lines += [
        "",
        "## Phân loại thuần trên GT crop (80 class COCO)",
        "",
        "| Classifier | top-1 | top-5 | số crop | classify ms/ảnh | peak RSS (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for key, name in CLASSIFIER_NAMES.items():
        r = tasks.get(key, {"error": "not run"})
        if "error" in r:
            lines.append(f"| {name} | LỖI: {r['error']} | — | — | — | — |")
        else:
            lines.append(
                f"| {name} | {r['top1_acc']:.2%} | {r['top5_acc']:.2%} "
                f"| {r['num_crops']} | {r['classify_ms_per_image']:.0f} "
                f"| {r['peak_rss_mb']:.0f} |")

    lines += ["", FAIRNESS_NOTES]
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    out = RESULTS_DIR / "REPORT.md"
    out.write_text(build_report(metrics))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Chạy test, xác nhận PASS**

```bash
uv run pytest tests/test_report.py -v
```

Expected: 4 test PASS.

- [ ] **Step 5: Chạy toàn bộ test suite**

```bash
uv run pytest tests/ -v
```

Expected: tất cả PASS (boxes + coco_categories + classifier_config + run_benchmark + report).

- [ ] **Step 6: Commit**

```bash
git add benchmark/report.py tests/test_report.py
git commit -m "feat(benchmark): REPORT.md generator with ranking, GT-crop and fairness notes"
```

---

### Task 9: Smoke test toàn bộ — 5 ảnh × 7 task (theo spec, bắt buộc trước full run)

**Files:** không tạo file mới — chạy và sửa lỗi nếu có.

- [ ] **Step 1: Chạy smoke đầy đủ 7 task với 5 ảnh**

```bash
uv run python -m benchmark.run_benchmark --num-images 5
```

Expected: 7 section `=== combo1 === ... === gtcrop_siglip ===` chạy lần lượt, không task nào lỗi. Lần đầu sẽ build cache text embeddings coco cho coca/siglip nếu chưa có (nhanh — 80 class). Khoảng vài phút tổng (SigLIP load 3.5GB × 3 task là phần chậm nhất).

- [ ] **Step 2: Verify metrics.json đủ 7 task, không lỗi**

```bash
uv run python -c "
import json
m = json.load(open('benchmark/results/metrics.json'))
errs = {k: v['error'] for k, v in m['tasks'].items() if 'error' in v}
assert len(m['tasks']) == 7, m['tasks'].keys()
assert not errs, errs
print('SMOKE OK — 7/7 tasks')
"
```

Expected: `SMOKE OK — 7/7 tasks`. Nếu task nào lỗi: đọc traceback của task đó trong output Step 1, sửa (dùng superpowers:systematic-debugging), chạy lại riêng task đó bằng `--task <tên>` rồi lặp lại từ Step 1.

- [ ] **Step 3: Sinh và đọc REPORT.md smoke**

```bash
uv run python -m benchmark.report
cat benchmark/results/REPORT.md
```

Expected: 2 bảng đủ 5 dòng pipeline + 2 dòng classifier, có section "Ghi chú công bằng". Số liệu 5 ảnh chỉ để kiểm format, không có ý nghĩa thống kê.

- [ ] **Step 4: Commit (nếu có sửa lỗi phát sinh)**

```bash
git add -A backend-2-stage
git commit -m "fix(benchmark): smoke-run fixes for 5-image full pass" || echo "nothing to commit"
```

---

### Task 10: Full run 300 ảnh + báo cáo cuối

**Files:**
- Output: `backend-2-stage/benchmark/results/metrics.json`, `backend-2-stage/benchmark/results/REPORT.md` (commit cả hai)

- [ ] **Step 1: Tải đủ 300 ảnh (chỉ tải phần thiếu, ~50MB)**

```bash
uv run python -m benchmark.download_coco --num-images 300
```

Expected: `Images: 295 downloaded, 5 already present, ...` (con số failed nếu có sẽ được benchmark bỏ qua và log).

- [ ] **Step 2: Chạy full benchmark (~20-40 phút trên MPS — chạy nền, theo dõi log)**

```bash
uv run python -m benchmark.run_benchmark --num-images 300 2>&1 | tee benchmark/results/full_run.log
```

Expected: 7 task hoàn tất; `metrics.json` được ghi lại sau mỗi task (ngắt giữa chừng không mất kết quả đã chạy; chạy lại với `--tasks <các task còn thiếu>` nếu cần — lưu ý parent ghi đè metrics.json nên khi chạy bù, merge tay hoặc chạy lại đủ danh sách task còn thiếu rồi ghép bằng cách chạy `--tasks` với toàn bộ 7 task trừ khi tất cả fragment `metrics_*.json` còn nguyên).

- [ ] **Step 3: Sinh REPORT.md cuối**

```bash
uv run python -m benchmark.report
cat benchmark/results/REPORT.md
```

Expected: bảng xếp hạng 5 dòng với mAP có ý nghĩa (tham khảo: rfdetr_ref thường dẫn đầu vì lợi thế sân nhà; câu hỏi chính là combo2 vs combo1 và khoảng cách combo3/4 với rfdetr_ref), bảng GT-crop trả lời "CoCa vs SigLIP thuần phân loại", bảng tài nguyên đầy đủ.

- [ ] **Step 4: Commit kết quả**

```bash
git add -f benchmark/results/metrics.json benchmark/results/REPORT.md
git add benchmark/results/full_run.log 2>/dev/null || true
git commit -m "docs(benchmark): full 300-image benchmark results + report"
```

(`-f` không cần thiết vì gitignore không match 2 file này — nhưng vô hại.)

- [ ] **Step 5: Verification trước khi báo hoàn thành**

Dùng superpowers:verification-before-completion: chạy `uv run pytest tests/ -v` lần cuối (tất cả PASS), xác nhận REPORT.md tồn tại và đủ 3 bảng, rồi mới báo cáo kết quả + đề xuất bước tiếp (quyết định đổi model là việc RIÊNG, ngoài phạm vi — theo spec).

---

## Self-Review (đã chạy)

**Spec coverage:**
- Ma trận 4 combo + dòng tham chiếu RF-DETR ✓ (Task 7: `DETECT_TASKS`)
- Nguồn model: YOLOE sẵn có ✓, RF-DETR transformers ✓ (Task 6), CoCa sẵn có ✓, SigLIP open_clip ✓ (Task 3-4)
- Dataset 300 ảnh tham số hoá `--num-images`, tải idempotent ✓ (Task 5)
- Label set "coco" 80 class zero-shot ✓ (Task 2-3)
- Score = conf × prob; dòng tham chiếu dùng score gốc ✓ (Task 7 `run_detect_task`)
- 3 phép đo: mAP+AP50 pycocotools ✓, GT-crop top1/top5 ✓, latency theo stage + peak RSS ✓
- classifier.py giữ alias `CocaClassifier`, cache cũ map tên cũ ✓ (Task 3, verify Step 6 "không thấy Building")
- pyproject + pycocotools, transformers ✓ (Task 1)
- Công bằng: ghi trong REPORT.md ✓ (Task 8 `FAIRNESS_NOTES` — đủ 3 ý bắt buộc của spec + 3 ý bổ sung)
- Lỗi & biên: ảnh hỏng skip+log+đếm ✓, RF-DETR MPS fallback CPU + ghi chú trong report ✓, combo crash → error trong metrics.json, task khác chạy tiếp ✓ (subprocess isolation)
- Kiểm thử: unit test mapping category_id ↔ index ✓ (Task 2), smoke 5 ảnh trước full ✓ (Task 9)
- YAGNI tôn trọng: không SigLIP 2, không LVIS eval, không đổi default app, không đo mask ✓

**Placeholder scan:** không còn TBD/TODO; mọi step code đều có code đầy đủ; mọi lệnh có expected output.

**Type consistency:** `Detection(label, confidence, x1..y2)` dùng nhất quán; `ZeroShotClassifier(model_key, device, label_sets)` + `classify(crops, top_k, label_set)` khớp giữa Task 3 và Task 7; key metrics (`map`, `ap50`, `detect_ms_per_image`, `classify_ms_per_image`, `peak_rss_mb`, `top1_acc`, `top5_acc`, `num_crops`, `detector_fell_back_to_cpu`) khớp giữa Task 7 (ghi) và Task 8 fixture/report (đọc).
