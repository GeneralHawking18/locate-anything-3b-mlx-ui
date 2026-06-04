# Two-Stage Pipeline (YOLOE-26X + CoCa) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Backend FastAPI mới trong `backend-2-stage/` chạy pipeline 2 model — YOLOE-26X prompt-free detect toàn bộ vật thể → crop → CoCa ViT-L-14 phân loại zero-shot theo 1000 class ImageNet — kèm toggle trên frontend React sẵn có.

**Architecture:** Service FastAPI độc lập (port **8002**, backend cũ đang dùng 8001) load 2 model một lần lúc startup. YOLOE trả bbox pixel + label gốc; mỗi bbox được pad 10%, crop, batch qua CoCa image encoder rồi so cosine với ma trận text embeddings ImageNet (precompute + cache ra file). Kết quả JSON + ảnh annotated base64, hiển thị qua frontend với toggle chế độ.

**Tech Stack:** Python 3.10+, uv, FastAPI, ultralytics (YOLOE-26X-PF), open_clip_torch (CoCa), PyTorch MPS, OpenCV, React/Vite.

**Spec:** `docs/superpowers/specs/2026-06-04-two-stage-yoloe-coca-design.md`

---

## File Structure

| File | Trách nhiệm |
|---|---|
| `backend-2-stage/pyproject.toml` | Khai báo dependencies (uv) |
| `backend-2-stage/boxes.py` | Logic thuần: pad bbox 10% + clamp biên ảnh + lọc box nhỏ (<16px) |
| `backend-2-stage/detector.py` | `YoloeDetector` — wrap YOLOE-26X-PF, trả `list[Detection]` |
| `backend-2-stage/classifier.py` | `CocaClassifier` — wrap CoCa open_clip, zero-shot ImageNet top-k, cache text embeddings |
| `backend-2-stage/app.py` | FastAPI: `POST /api/analyze`, `GET /health`, vẽ annotation |
| `backend-2-stage/tests/test_boxes.py` | Unit test cho boxes.py (pytest, không cần model) |
| `backend-2-stage/test_pipeline.py` | Script integration end-to-end trên ảnh mẫu |
| `frontend/src/App.jsx` | Thêm toggle chế độ + gọi API mới port 8002 |
| `README.md` | Thêm hướng dẫn chạy backend-2-stage |

**Lưu ý chung cho mọi task:**
- Mọi lệnh python chạy qua `uv run` từ thư mục `backend-2-stage/`.
- Model weights tự tải lần đầu chạy (YOLOE ~120MB từ GitHub releases, CoCa ~2.5GB từ HuggingFace) — lần chạy đầu sẽ chậm, đó là bình thường, KHÔNG phải bug.
- Lần đầu khởi động, CoCa cần build text embeddings cho 1000 class (~1-3 phút trên MPS), sau đó cache vào `backend-2-stage/imagenet_text_embeddings.pt` — các lần sau load tức thì.

---

### Task 1: Scaffold backend-2-stage

**Files:**
- Create: `backend-2-stage/pyproject.toml`
- Create: `backend-2-stage/.gitignore`

- [ ] **Step 1: Viết pyproject.toml**

```toml
[project]
name = "backend-2-stage"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "fastapi>=0.128.0",
    "httpx>=0.27.0",
    "numpy>=1.26.0",
    "opencv-python-headless>=4.9.0",
    "open-clip-torch>=2.26.0",
    "pillow>=10.4.0",
    "pydantic>=2.0.0",
    "torch>=2.4.0",
    "torchvision>=0.19.0",
    "ultralytics>=8.3.0",
    "uvicorn[standard]>=0.39.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.uv]
dev-dependencies = [
    "pytest>=8.0.0",
    "ruff>=0.4.0",
]

[tool.hatch.build.targets.wheel]
packages = ["."]
```

- [ ] **Step 2: Viết .gitignore**

```gitignore
__pycache__/
*.pt
.venv/
```

(`*.pt` chặn commit nhầm weights YOLOE và file cache text embeddings — đều tái tạo được.)

- [ ] **Step 3: Cài dependencies**

Run: `cd backend-2-stage && uv sync`
Expected: tạo `.venv/` và `uv.lock`, exit 0. (torch + ultralytics nặng, có thể mất vài phút.)

- [ ] **Step 4: Xác minh ultralytics hỗ trợ YOLOE-26**

Run: `cd backend-2-stage && uv run python -c "from ultralytics import YOLOE; m = YOLOE('yoloe-26x-seg-pf.pt'); print('OK', type(m).__name__)"`
Expected: tự tải `yoloe-26x-seg-pf.pt` (~120MB) rồi in `OK YOLOE`.
Nếu lỗi "model not found / unsupported": chạy `uv add 'ultralytics>=8.4.0'` để lên bản mới nhất rồi thử lại.

- [ ] **Step 5: Xác minh open_clip có CoCa + metadata ImageNet**

Run: `cd backend-2-stage && uv run python -c "import open_clip; from open_clip import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES, build_zero_shot_classifier; print(len(IMAGENET_CLASSNAMES), len(OPENAI_IMAGENET_TEMPLATES)); print('coca_ViT-L-14' in open_clip.list_models())"`
Expected: `1000 80` và `True`.

- [ ] **Step 6: Commit**

```bash
git add backend-2-stage/pyproject.toml backend-2-stage/.gitignore backend-2-stage/uv.lock
git commit -m "feat(2stage): scaffold backend-2-stage with uv project"
```

---

### Task 2: boxes.py — pad/clamp/filter bbox (TDD)

**Files:**
- Create: `backend-2-stage/boxes.py`
- Test: `backend-2-stage/tests/test_boxes.py`

- [ ] **Step 1: Viết failing tests**

Tạo `backend-2-stage/tests/__init__.py` rỗng, rồi `backend-2-stage/tests/test_boxes.py`:

```python
from boxes import expand_and_clamp, is_too_small


def test_expand_adds_10_percent_padding():
    # box 100x100 tại (100,100) trong ảnh 1000x1000 -> pad 10 px mỗi phía
    assert expand_and_clamp(100, 100, 200, 200, 1000, 1000) == (90, 90, 210, 210)


def test_expand_clamps_to_image_bounds():
    # box sát mép trái-trên: không được âm
    assert expand_and_clamp(0, 0, 100, 100, 1000, 1000) == (0, 0, 110, 110)
    # box sát mép phải-dưới: không vượt kích thước ảnh
    assert expand_and_clamp(900, 900, 1000, 1000, 1000, 1000) == (890, 890, 1000, 1000)


def test_is_too_small():
    assert is_too_small(0, 0, 15, 100) is True   # rộng 15 < 16
    assert is_too_small(0, 0, 100, 15) is True   # cao 15 < 16
    assert is_too_small(0, 0, 16, 16) is False   # đúng 16 thì OK
```

- [ ] **Step 2: Chạy test xác nhận fail**

Run: `cd backend-2-stage && uv run pytest tests/test_boxes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'boxes'`

- [ ] **Step 3: Viết boxes.py**

```python
"""Pure-logic helpers for bbox padding, clamping, and size filtering."""

PAD_RATIO = 0.10
MIN_SIDE = 16


def expand_and_clamp(
    x1: float, y1: float, x2: float, y2: float,
    img_w: int, img_h: int, pad_ratio: float = PAD_RATIO,
) -> tuple[int, int, int, int]:
    """Expand a box by pad_ratio on each side, clamped to image bounds."""
    pad_x = (x2 - x1) * pad_ratio
    pad_y = (y2 - y1) * pad_ratio
    return (
        max(0, int(x1 - pad_x)),
        max(0, int(y1 - pad_y)),
        min(img_w, int(x2 + pad_x)),
        min(img_h, int(y2 + pad_y)),
    )


def is_too_small(x1: int, y1: int, x2: int, y2: int, min_side: int = MIN_SIDE) -> bool:
    """True if either side of the box is shorter than min_side pixels."""
    return (x2 - x1) < min_side or (y2 - y1) < min_side
```

- [ ] **Step 4: Chạy test xác nhận pass**

Run: `cd backend-2-stage && uv run pytest tests/test_boxes.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add backend-2-stage/boxes.py backend-2-stage/tests/
git commit -m "feat(2stage): add bbox pad/clamp/filter helpers with tests"
```

---

### Task 3: detector.py — YoloeDetector

**Files:**
- Create: `backend-2-stage/detector.py`
- Create: `backend-2-stage/check_detector.py` (script xác minh thủ công, chạy model thật)

- [ ] **Step 1: Viết detector.py**

```python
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
```

- [ ] **Step 2: Viết check_detector.py**

```python
"""Manual check: run YOLOE on a sample image and print detections."""

import sys

import httpx
from PIL import Image
from io import BytesIO

from detector import YoloeDetector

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
```

- [ ] **Step 3: Chạy check script**

Run: `cd backend-2-stage && uv run python check_detector.py`
Expected: `device = mps`, và ≥ 4 object trên ảnh bus.jpg (bus, người...). Label là tên class từ vocab prompt-free (~4.5K class), không cần khớp chính xác — chỉ cần hợp lý.

- [ ] **Step 4: Commit**

```bash
git add backend-2-stage/detector.py backend-2-stage/check_detector.py
git commit -m "feat(2stage): add YOLOE-26X prompt-free detector"
```

---

### Task 4: classifier.py — CocaClassifier

**Files:**
- Create: `backend-2-stage/classifier.py`
- Create: `backend-2-stage/check_classifier.py`

- [ ] **Step 1: Viết classifier.py**

```python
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
            return torch.load(CACHE_FILE, map_location=self.device)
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
```

- [ ] **Step 2: Viết check_classifier.py**

```python
"""Manual check: classify a sample image crop with CoCa zero-shot ImageNet."""

from io import BytesIO

import httpx
from PIL import Image

from classifier import CocaClassifier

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
```

- [ ] **Step 3: Chạy check script (lần đầu tải ~2.5GB weights + build embeddings)**

Run: `cd backend-2-stage && uv run python check_classifier.py`
Expected: `device = mps`, top-3 chứa class liên quan xe bus (ví dụ `minibus`, `trolleybus`, `school bus`).

- [ ] **Step 4: Chạy lại để xác minh cache embeddings hoạt động**

Run: `cd backend-2-stage && uv run python check_classifier.py`
Expected: KHÔNG in dòng "Building ImageNet text embeddings" (load từ `imagenet_text_embeddings.pt`), kết quả như cũ, khởi động nhanh hơn rõ rệt.

- [ ] **Step 5: Commit**

```bash
git add backend-2-stage/classifier.py backend-2-stage/check_classifier.py
git commit -m "feat(2stage): add CoCa zero-shot ImageNet classifier with embedding cache"
```

---

### Task 5: app.py — FastAPI ghép pipeline

**Files:**
- Create: `backend-2-stage/app.py`

- [ ] **Step 1: Viết app.py**

```python
"""FastAPI server: 2-stage pipeline — YOLOE-26X detect -> CoCa ImageNet classify.

POST /api/analyze {image_url | image_base64, conf?, top_k?}
  -> {success, objects: [{bbox, yoloe_label, confidence, imagenet_labels}],
      result_image_base64}
"""

import asyncio
import base64
import io
from contextlib import asynccontextmanager
from functools import partial
from typing import Optional

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from boxes import expand_and_clamp, is_too_small
from classifier import CocaClassifier
from detector import YoloeDetector

detector: YoloeDetector | None = None
classifier: CocaClassifier | None = None

COLORS_BGR = [
    (0, 200, 0),
    (60, 90, 230),
    (0, 180, 200),
    (0, 140, 255),
    (160, 60, 200),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, classifier
    detector = YoloeDetector()
    classifier = CocaClassifier()
    print(f"Models loaded (device={detector.device}).")
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Req(BaseModel):
    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    conf: float = Field(default=0.25, ge=0.01, le=0.99)
    top_k: int = Field(default=3, ge=1, le=10)


def _run_pipeline(image: Image.Image, conf: float, top_k: int) -> list[dict]:
    detections = detector.detect(image, conf=conf)
    img_w, img_h = image.size

    kept, crops = [], []
    for det in detections:
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2, img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))

    labels_per_crop = classifier.classify(crops, top_k=top_k)

    return [
        {
            "bbox": {"x1": det.x1, "y1": det.y1, "x2": det.x2, "y2": det.y2},
            "yoloe_label": det.label,
            "confidence": round(det.confidence, 3),
            "imagenet_labels": labels,
        }
        for det, labels in zip(kept, labels_per_crop)
    ]


def _annotate(image: Image.Image, objects: list[dict]) -> str:
    """Draw boxes; label = ImageNet top-1 + score, with YOLOE label beneath."""
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = max(0.5, min(w, h) / 900)
    txt_thick = max(1, round(fscale))
    box_thick = txt_thick + 1

    for i, obj in enumerate(objects):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        b = obj["bbox"]
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick)

        top1 = obj["imagenet_labels"][0]
        label = f"{top1['label'][:30]} {top1['score'] * 100:.0f}%"

        (tw, th), baseline = cv2.getTextSize(label, font, fscale, txt_thick)
        pad = 4
        full_h = th + baseline
        if y1 > full_h + pad * 2:
            bg_y1, bg_y2, txt_y = y1 - full_h - pad * 2, y1, y1 - baseline - pad
        else:
            bg_y1 = y1
            bg_y2 = min(y1 + full_h + pad * 2, h - 1)
            txt_y = min(y1 + th + pad, h - 1)
        bg_x2 = min(x1 + tw + pad * 2, w - 1)
        cv2.rectangle(img, (x1, bg_y1), (bg_x2, bg_y2), color, cv2.FILLED)
        cv2.putText(img, label, (x1 + pad, txt_y), font, fscale,
                    (0, 0, 0), txt_thick + 2, cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad, txt_y), font, fscale,
                    (255, 255, 255), txt_thick, cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.get("/health")
async def health():
    return {"status": "ok", "device": detector.device if detector else None}


@app.post("/api/analyze")
async def analyze(req: Req):
    if not req.image_url and not req.image_base64:
        raise HTTPException(status_code=400, detail="Provide image_url or image_base64")

    try:
        if req.image_url:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                r = await client.get(req.image_url)
                r.raise_for_status()
            image = Image.open(io.BytesIO(r.content)).convert("RGB")
        else:
            b64 = req.image_base64.split(",")[-1]
            image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot load image: {e}")

    try:
        objects = await asyncio.get_event_loop().run_in_executor(
            None, partial(_run_pipeline, image, req.conf, req.top_k)
        )
        if not objects:
            return {"success": False, "objects": [], "error": "No detections found"}
        return {
            "success": True,
            "objects": objects,
            "result_image_base64": _annotate(image, objects),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 2: Khởi động server**

Run: `cd backend-2-stage && uv run uvicorn app:app --host 0.0.0.0 --port 8002` (chạy nền hoặc terminal riêng)
Expected: log `Models loaded (device=mps).` rồi `Uvicorn running on http://0.0.0.0:8002`

- [ ] **Step 3: Test health**

Run: `curl -s http://localhost:8002/health`
Expected: `{"status":"ok","device":"mps"}`

- [ ] **Step 4: Test analyze với URL ảnh**

Run:
```bash
curl -s -X POST http://localhost:8002/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"image_url": "https://ultralytics.com/images/bus.jpg"}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['success'], len(d['objects'])); [print(o['yoloe_label'], '->', o['imagenet_labels'][0]['label']) for o in d['objects']]"
```
Expected: `True` + ≥4 objects, mỗi object có cả yoloe_label lẫn ImageNet top-1 hợp lý (bus → minibus/trolleybus...). Response có key `result_image_base64` bắt đầu bằng `data:image/jpeg;base64,`.

- [ ] **Step 5: Test lỗi 400**

Run: `curl -s -o /dev/null -w "%{http_code}" -X POST http://localhost:8002/api/analyze -H 'Content-Type: application/json' -d '{}'`
Expected: `400`

- [ ] **Step 6: Commit**

```bash
git add backend-2-stage/app.py
git commit -m "feat(2stage): add FastAPI server wiring detect->crop->classify pipeline"
```

---

### Task 6: test_pipeline.py — integration end-to-end

**Files:**
- Create: `backend-2-stage/test_pipeline.py`

- [ ] **Step 1: Viết test_pipeline.py**

Script chạy trực tiếp (không qua HTTP) để xác minh nhanh toàn pipeline; nhận URL ảnh tùy chọn làm arg.

```python
"""End-to-end pipeline check without HTTP: detect -> crop -> classify.

Usage: uv run python test_pipeline.py [image_url]
"""

import sys
from io import BytesIO

import httpx
from PIL import Image

from boxes import expand_and_clamp, is_too_small
from classifier import CocaClassifier
from detector import YoloeDetector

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
```

- [ ] **Step 2: Chạy**

Run: `cd backend-2-stage && uv run python test_pipeline.py`
Expected: in danh sách object với cả 2 nhãn, kết thúc bằng `PIPELINE OK`.

- [ ] **Step 3: Commit**

```bash
git add backend-2-stage/test_pipeline.py
git commit -m "feat(2stage): add end-to-end pipeline check script"
```

---

### Task 7: Frontend — toggle chế độ 2-Stage

**Files:**
- Modify: `frontend/src/App.jsx`

Backend cũ: `POST http://localhost:8001/api/locate` (cần prompt). Backend mới: `POST http://localhost:8002/api/analyze` (không cần prompt). Cả hai trả `{success, result_image_base64, ...}` nên phần hiển thị kết quả dùng chung.

- [ ] **Step 1: Thêm state `mode` và sửa handleSubmit**

Trong `frontend/src/App.jsx`, thêm state ngay sau dòng `const [prompt, setPrompt] = ...` (dòng 7):

```jsx
const [mode, setMode] = useState('locate'); // 'locate' | 'auto'
```

Thay toàn bộ hàm `handleSubmit` (dòng 42-67) bằng:

```jsx
const handleSubmit = async (e) => {
    e.preventDefault();
    if (!previewImage) { setError("Please provide an image URL or upload an image."); return; }
    if (mode === 'locate' && !prompt) { setError("Please provide a prompt."); return; }

    setLoading(true);
    reset();

    try {
      const payload = {};
      if (imageBase64) payload.image_base64 = imageBase64;
      else payload.image_url = imageUrl;

      let endpoint;
      if (mode === 'locate') {
        payload.prompt = prompt;
        endpoint = 'http://localhost:8001/api/locate';
      } else {
        endpoint = 'http://localhost:8002/api/analyze';
      }

      const { data } = await axios.post(endpoint, payload);

      if (data.success) {
        setResultImage(data.result_image_base64);
      } else {
        setError(data.error || "Failed to analyze image.");
      }
    } catch (err) {
      setError(err.response?.data?.detail || "An error occurred while connecting to the server.");
    } finally {
      setLoading(false);
    }
  };
```

- [ ] **Step 2: Thêm UI toggle + ẩn ô prompt ở chế độ auto**

Trong JSX, ngay sau `<form onSubmit={handleSubmit}>` (dòng 80), thêm:

```jsx
<div className="input-group">
  <label>Mode</label>
  <div style={{ display: 'flex', gap: '8px' }}>
    <button
      type="button"
      className={`submit-btn ${mode === 'locate' ? '' : 'inactive'}`}
      style={mode === 'locate' ? {} : { opacity: 0.45 }}
      onClick={() => { setMode('locate'); reset(); }}
    >
      LocateAnything (prompt)
    </button>
    <button
      type="button"
      className={`submit-btn ${mode === 'auto' ? '' : 'inactive'}`}
      style={mode === 'auto' ? {} : { opacity: 0.45 }}
      onClick={() => { setMode('auto'); reset(); }}
    >
      2-Stage Auto Detect
    </button>
  </div>
</div>
```

Bọc điều kiện quanh input-group của prompt (dòng 81-90 cũ): chỉ render khi `mode === 'locate'`:

```jsx
{mode === 'locate' && (
  <div className="input-group">
    <label>Target Object Prompt</label>
    <input
      type="text"
      value={prompt}
      onChange={(e) => setPrompt(e.target.value)}
      placeholder="e.g. 'Locate the red car'"
      className="input-field"
    />
  </div>
)}
```

Sửa nhãn nút submit (dòng 123-127 cũ) cho khớp chế độ:

```jsx
<button type="submit" className="submit-btn" disabled={loading}>
  {loading
    ? <><Loader2 size={20} className="spinner" /> Analyzing...</>
    : <><Locate size={20} /> {mode === 'locate' ? 'Locate Object' : 'Detect All Objects'}</>}
</button>
```

- [ ] **Step 3: Chạy frontend + test thủ công**

Run: `cd frontend && npm run dev` (backend-2-stage đang chạy port 8002)
Expected:
- Chế độ "2-Stage Auto Detect": ô prompt biến mất, dán URL `https://ultralytics.com/images/bus.jpg` → bấm nút → ảnh kết quả hiện bbox với nhãn ImageNet + %.
- Chế độ "LocateAnything (prompt)": hoạt động như cũ (nếu backend cũ đang chạy port 8001).

- [ ] **Step 4: Commit**

```bash
git add frontend/src/App.jsx
git commit -m "feat(frontend): add 2-stage auto-detect mode toggle"
```

---

### Task 8: Cập nhật README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Thêm section sau phần hướng dẫn backend cũ**

```markdown
## 🔬 Backend 2-Stage (YOLOE-26X + CoCa) — Tự động phát hiện mọi vật thể

Pipeline 2 model không cần prompt: **YOLOE-26X prompt-free** phát hiện toàn bộ vật thể, sau đó **CoCa ViT-L-14** (LAION, qua `open_clip`) phân loại từng vật thể theo 1000 class ImageNet. Cả hai chạy trên GPU Metal (MPS).

### Chạy backend 2-stage

```bash
cd backend-2-stage
uv sync
uv run uvicorn app:app --host 0.0.0.0 --port 8002
```

Lần chạy đầu tiên sẽ:
1. Tự tải weights YOLOE (`yoloe-26x-seg-pf.pt`, ~120MB) và CoCa (~2.5GB từ HuggingFace).
2. Build text embeddings cho 1000 class ImageNet (~1-3 phút), cache vào `imagenet_text_embeddings.pt` — các lần sau khởi động nhanh.

### API

`POST /api/analyze` — body: `{"image_url": "..."}` hoặc `{"image_base64": "..."}`, tùy chọn `"conf"` (mặc định 0.25) và `"top_k"` (mặc định 3).

Trên Web UI, chọn chế độ **"2-Stage Auto Detect"**.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add backend-2-stage setup instructions"
```

---

## Self-Review Notes

- **Spec coverage:** detect (Task 3), crop pad/filter (Task 2), classify + cache embeddings (Task 4), API + annotate + error handling 400/empty/MPS-fallback (Task 5 + `pick_device` trong Task 3/4), test end-to-end (Task 6), frontend toggle (Task 7). Port đổi 8001→8002 so với spec gốc vì frontend đang dùng 8001 cho backend cũ — spec đã được cập nhật.
- **Out of scope (đúng spec):** không dùng segmentation mask, không caption tự do, không Docker.
- **Type consistency:** `Detection(label, confidence, x1..y2)` dùng nhất quán ở Task 3/5/6; `classify() -> list[list[{label, score}]]` nhất quán ở Task 4/5/6.
