# LLMDet-L Detector Adapter — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapter `LlmdetDetector` (LLMDet-Large, open-vocab, prompt = 1203 class LVIS chia chunk) cùng interface `detect()` với YoloeDetector/RfDetrDetector + smoke bằng mắt trên 2 ảnh `data/`, đo giây/ảnh trên MPS.

**Architecture:** 1 file adapter mới trong `benchmark/` theo đúng khuôn `detector_rfdetr.py`. Hai hàm thuần module-level (`pack_classes` đóng gói vocab theo budget token, `class_agnostic_nms` khử trùng lặp xuyên chunk) để test không cần model. Class `LlmdetDetector` load `iSEE-Laboratory/llmdet_large` qua HF transformers, forward từng chunk, gộp + NMS, fallback MPS→CPU một lần.

**Tech Stack:** transformers 5.10.2 (đã cài — có `MMGroundingDinoForObjectDetection`), torch/MPS, PIL, pytest.

**Spec:** `docs/superpowers/specs/2026-06-05-llmdet-adapter-design.md`

**Facts đã xác minh (đừng tra lại):**
- Checkpoint `iSEE-Laboratory/llmdet_large` (0.3B, Apache-2.0) load qua `AutoModelForZeroShotObjectDetection` + `AutoProcessor`; usage theo model card: `processor(images=img, text=[[<tên class>...]], return_tensors="pt")` → `model(**inputs)` → `processor.post_process_grounded_object_detection(outputs, threshold=…, target_sizes=[(h, w)])` → `[{"scores", "boxes", "labels"/"text_labels"}]`, boxes xyxy pixel.
- Họ Grounding-DINO giới hạn `max_text_len=256` token (BERT) → 1203 tên LVIS phải chia chunk; score là sigmoid độc lập từng class nên gộp xuyên chunk an toàn về ngữ nghĩa.
- `lvis_classes.txt` (1203 dòng) ở `backend-2-stage/`, có `alligator` (dòng 6), `camel` (188), `crab` (320).
- `Detection` dataclass (label, confidence, x1, y1, x2, y2) và `pick_device()` ở `detector.py` (root backend-2-stage).
- Kết quả RF-DETR + CoCa trên 2 ảnh `data/` đã có sẵn (`*_result_rfdetr_coca_*.jpg`) để so bằng mắt: RF-DETR bỏ sót cá sấu/cua/lạc đà ở ảnh lưới động vật, bắt 60 box ở ảnh giao thông.

**Quy ước:** mọi lệnh chạy từ `backend-2-stage/`. Script smoke đặt ở `/tmp/` (không commit), chạy với `PYTHONPATH=/Users/mac/workspaces/vlm_test/backend-2-stage` vì script nằm ngoài project.

---

## File Structure

```
backend-2-stage/
├── benchmark/
│   └── detector_llmdet.py       # MỚI: pack_classes, class_agnostic_nms, LlmdetDetector
├── tests/
│   └── test_llmdet_chunking.py  # MỚI: test thuần logic (không load model, không mạng)
└── (không sửa file nào khác)
/tmp/run_llmdet_coca.py          # script smoke (không commit)
```

---

### Task 1: Hàm thuần `pack_classes` + `class_agnostic_nms` (TDD)

**Files:**
- Create: `backend-2-stage/benchmark/detector_llmdet.py` (phần hàm thuần — class thêm ở Task 2)
- Test: `backend-2-stage/tests/test_llmdet_chunking.py`

- [ ] **Step 1: Viết failing test** — tạo `tests/test_llmdet_chunking.py`:

```python
from benchmark.detector_llmdet import class_agnostic_nms, pack_classes
from detector import Detection


def word_count(name: str) -> int:
    """Fake tokenizer: 1 token mỗi từ (logic đóng gói không phụ thuộc tokenizer thật)."""
    return len(name.split())


def test_pack_classes_respects_budget_and_order():
    names = ["cat", "polar bear", "dog", "fire hydrant", "ant"]
    chunks = pack_classes(names, word_count, budget=3)
    # tham lam theo thứ tự: [cat(1)+polar bear(2)=3], [dog(1)+fire hydrant(2)=3], [ant(1)]
    assert chunks == [["cat", "polar bear"], ["dog", "fire hydrant"], ["ant"]]


def test_pack_classes_loses_nothing_and_keeps_order():
    names = [f"class {i}" for i in range(100)]  # mỗi tên 2 token
    chunks = pack_classes(names, word_count, budget=7)  # 3 tên/chunk
    flat = [n for c in chunks for n in c]
    assert flat == names                       # không sót, không trùng, đúng thứ tự
    assert all(sum(word_count(n) for n in c) <= 7 for c in chunks)


def test_pack_classes_single_name_over_budget_gets_own_chunk():
    # tên dài hơn budget vẫn phải được giữ (một mình một chunk) thay vì bị bỏ
    chunks = pack_classes(["a b c d", "e"], word_count, budget=2)
    assert chunks == [["a b c d"], ["e"]]


def _det(conf, x1, y1, x2, y2, label="x"):
    return Detection(label, conf, x1, y1, x2, y2)


def test_nms_merges_near_duplicates_keeps_highest_score():
    a = _det(0.9, 0, 0, 100, 100, "fox")
    b = _det(0.7, 2, 2, 100, 100, "cub")     # IoU ~0.96 với a -> bị đè
    kept = class_agnostic_nms([b, a], iou_thr=0.7)
    assert kept == [a]


def test_nms_keeps_separate_and_nested_boxes():
    big = _det(0.9, 0, 0, 200, 200, "person")
    nested = _det(0.8, 80, 80, 120, 130, "tie")   # lồng trong big, IoU = 2000/40000 = 0.05
    far = _det(0.7, 300, 300, 400, 400, "dog")    # không chạm
    kept = class_agnostic_nms([big, nested, far], iou_thr=0.7)
    assert kept == [big, nested, far]


def test_nms_empty_input():
    assert class_agnostic_nms([], iou_thr=0.7) == []
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**

```bash
uv run pytest tests/test_llmdet_chunking.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'benchmark.detector_llmdet'`.

- [ ] **Step 3: Tạo `benchmark/detector_llmdet.py`** (mới chỉ có hàm thuần + hằng số):

```python
"""LLMDet-Large adapter — cùng interface detect() với YoloeDetector/RfDetrDetector.

Open-vocabulary: prompt = 1203 tên class LVIS. Họ Grounding-DINO giới hạn
max_text_len=256 token nên vocab chia thành nhiều chunk, forward từng chunk
rồi gộp bằng NMS class-agnostic (score là sigmoid độc lập từng class nên
gộp xuyên chunk không làm méo ranking). Đây cũng là protocol các tác giả
dùng khi đo LVIS (chunked evaluation).
"""

from collections.abc import Callable

from detector import Detection

MODEL_ID = "iSEE-Laboratory/llmdet_large"
# 256 (max_text_len) trừ dự phòng special tokens / separator
TOKEN_BUDGET = 240
# 2 box cùng cỡ chồng >70% gần như chắc chắn là một vật bị 2 chunk cùng bắt;
# vật lồng nhau khác cỡ có IoU thấp nên không bị đè oan
NMS_IOU = 0.7


def pack_classes(names: list[str], token_len: Callable[[str], int],
                 budget: int) -> list[list[str]]:
    """Đóng gói tham lam theo thứ tự, mỗi chunk tổng token <= budget.

    Tên dài hơn budget vẫn được giữ một mình một chunk (không bao giờ bỏ class).
    """
    chunks: list[list[str]] = []
    current: list[str] = []
    used = 0
    for name in names:
        n = token_len(name)
        if current and used + n > budget:
            chunks.append(current)
            current, used = [], 0
        current.append(name)
        used += n
    if current:
        chunks.append(current)
    # spec: assert không sót/trùng class nào — chạy cả trong __init__ thật
    assert [n for c in chunks for n in c] == list(names), "chunking lost/duplicated classes"
    return chunks


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = ((a.x2 - a.x1) * (a.y2 - a.y1)
             + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)
    return inter / union if union > 0 else 0.0


def class_agnostic_nms(dets: list[Detection], iou_thr: float) -> list[Detection]:
    """Giữ box score cao nhất trong mỗi cụm chồng nhau, bỏ qua nhãn."""
    kept: list[Detection] = []
    for det in sorted(dets, key=lambda d: -d.confidence):
        if all(_iou(det, k) < iou_thr for k in kept):
            kept.append(det)
    return kept
```

- [ ] **Step 4: Chạy test, xác nhận PASS**

```bash
uv run pytest tests/test_llmdet_chunking.py -v
```

Expected: 6 test PASS.

(Lưu ý `test_nms_keeps_separate_and_nested_boxes` assert thứ tự `[big, nested, far]` — đúng vì NMS trả theo score giảm dần 0.9/0.8/0.7.)

- [ ] **Step 5: Chạy toàn bộ suite để chắc không vỡ gì**

```bash
uv run pytest tests/ -v
```

Expected: 27 PASS (21 cũ + 6 mới).

- [ ] **Step 6: Commit**

```bash
git add benchmark/detector_llmdet.py tests/test_llmdet_chunking.py
git commit -m "feat(benchmark): LVIS chunk packing + cross-chunk NMS for LLMDet adapter"
```

---

### Task 2: Class `LlmdetDetector` + smoke detect 1 ảnh

**Files:**
- Modify: `backend-2-stage/benchmark/detector_llmdet.py` (thêm class vào cuối file)

- [ ] **Step 1: Thêm class vào `benchmark/detector_llmdet.py`**

Thêm vào imports đầu file (sau `from collections.abc import Callable`):

```python
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from detector import Detection, pick_device
```

(Gộp với import `Detection` sẵn có thành một dòng `from detector import Detection, pick_device`.)

Thêm hằng số cạnh `MODEL_ID`:

```python
LVIS_FILE = Path(__file__).parent.parent / "lvis_classes.txt"
```

Thêm class vào cuối file:

```python
class LlmdetDetector:
    """Loads LLMDet-L once; detect() returns pixel-coordinate boxes (nhãn LVIS)."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.fell_back_to_cpu = False
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
            .to(self.device)
            .eval()
        )
        self.vocab = [
            line.strip()
            for line in LVIS_FILE.read_text().splitlines()
            if line.strip()
        ]
        tok = self.processor.tokenizer
        self.chunks = pack_classes(
            self.vocab,
            lambda name: len(tok(name, add_special_tokens=False).input_ids) + 1,
            TOKEN_BUDGET,
        )

    @torch.no_grad()
    def _detect(self, image: Image.Image, conf: float) -> list[Detection]:
        detections = []
        for chunk in self.chunks:
            inputs = self.processor(
                images=image, text=[chunk], return_tensors="pt"
            ).to(self.device)
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs, threshold=conf, target_sizes=[image.size[::-1]]  # (h, w)
            )[0]
            labels = result.get("text_labels", result.get("labels"))
            for score, label, box in zip(result["scores"], labels,
                                         result["boxes"]):
                x1, y1, x2, y2 = (int(v) for v in box.tolist())
                detections.append(Detection(
                    label=str(label), confidence=float(score),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                ))
        return class_agnostic_nms(detections, NMS_IOU)

    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        try:
            return self._detect(image, conf)
        except (NotImplementedError, RuntimeError) as e:
            if self.device == "cpu":
                raise
            print(f"LLMDet: {type(e).__name__} on {self.device} "
                  f"-> falling back to CPU: {e}")
            self.device = "cpu"
            self.model = self.model.to("cpu")
            self.fell_back_to_cpu = True
            return self._detect(image, conf)
```

(Nếu `result` là dict thường không có `.get` kiểu đó thì nó vẫn là dict — `.get` hoạt động; nếu transformers trả object khác dict, đổi sang `getattr(result, "text_labels", None) or result["labels"]` — xử lý khi smoke báo lỗi thật.)

- [ ] **Step 2: Verify import + chunking với tokenizer thật (chưa load model — processor nhẹ, tải nhanh)**

```bash
uv run python -c "
from transformers import AutoProcessor
from benchmark.detector_llmdet import pack_classes, TOKEN_BUDGET
from pathlib import Path
tok = AutoProcessor.from_pretrained('iSEE-Laboratory/llmdet_large').tokenizer
names = [l.strip() for l in Path('lvis_classes.txt').read_text().splitlines() if l.strip()]
chunks = pack_classes(names, lambda n: len(tok(n, add_special_tokens=False).input_ids) + 1, TOKEN_BUDGET)
flat = [n for c in chunks for n in c]
assert flat == names, 'mat class!'
print(f'{len(names)} classes -> {len(chunks)} chunks, max tokens/chunk:',
      max(sum(len(tok(n, add_special_tokens=False).input_ids) + 1 for n in c) for c in chunks))
"
```

Expected: in `1203 classes -> N chunks` (N khoảng 10-20), max tokens/chunk ≤ 240, không lỗi.

- [ ] **Step 3: Smoke detect trên 1 ảnh data/ (tải model ~1.2GB lần đầu — Bash timeout 600000ms; nếu đứt giữa chừng, chạy lại — HF hub tự resume)**

```bash
PYTHONPATH=. uv run python -c "
import time
from PIL import Image
from benchmark.detector_llmdet import LlmdetDetector

det = LlmdetDetector()
print(f'device={det.device}, {len(det.chunks)} chunks')
img = Image.open('/Users/mac/workspaces/vlm_test/data/image.png').convert('RGB')
t0 = time.perf_counter()
dets = det.detect(img, conf=0.3)
dt = time.perf_counter() - t0
print(f'detect: {dt:.1f}s, {len(dets)} detections (fell_back={det.fell_back_to_cpu})')
for d in sorted(dets, key=lambda d: -d.confidence)[:20]:
    print(f'  {d.label:25s} {d.confidence:.2f}  ({d.x1},{d.y1},{d.x2},{d.y2})')
assert len(dets) > 0
labels = {d.label for d in dets}
print('alligator?', any('alligator' in l for l in labels),
      '| camel?', any('camel' in l for l in labels),
      '| crab?', any('crab' in l for l in labels))
print('LLMDET OK')
"
```

Expected: `device=mps` (hoặc fallback CPU có log nguyên nhân), in thời gian detect (con số này là deliverable — ghi lại), ≥10 detection trên ảnh lưới 15 con vật, **ít nhất 1 trong 3 dòng alligator/camel/crab là True** (kỳ vọng cả 3), `LLMDET OK`. Nếu lỗi ở `post_process_grounded_object_detection` (signature/labels key): đọc traceback, sửa theo ghi chú Step 1, chạy lại.

- [ ] **Step 4: Chạy lại toàn bộ test suite**

```bash
uv run pytest tests/ -v
```

Expected: 27 PASS.

- [ ] **Step 5: Commit**

```bash
git add benchmark/detector_llmdet.py
git commit -m "feat(benchmark): LlmdetDetector adapter (LLMDet-L, LVIS vocab, chunked prompts)"
```

---

### Task 3: Smoke đầy đủ — LLMDet + CoCa trên 2 ảnh, xuất ảnh kết quả + số tốc độ

**Files:**
- Create: `/tmp/run_llmdet_coca.py` (KHÔNG commit)
- Output: `data/*_result_llmdet_coca_{imagenet,lvis}.jpg` (data/ untracked — không commit)

- [ ] **Step 1: Tạo `/tmp/run_llmdet_coca.py`** (bản sao có sửa của script RF-DETR hôm trước — đổi detector + thêm đo thời gian):

```python
"""LLMDet-L + CoCa on repo-root data/ images. PYTHONPATH=backend-2-stage."""
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchmark.detector_llmdet import LlmdetDetector
from boxes import covers_most_of_image, expand_and_clamp, is_too_small
from classifier import ZeroShotClassifier

DATA = Path("/Users/mac/workspaces/vlm_test/data")
SOURCES = [DATA / "image.png", DATA / "image copy.png"]
COLORS_BGR = [(0, 200, 0), (60, 90, 230), (0, 180, 200), (0, 140, 255), (160, 60, 200)]


def annotate(image, objects, out_path):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = max(0.5, min(w, h) / 900)
    txt_thick = max(1, round(fscale))
    box_thick = txt_thick + 1
    for i, (det, labels) in enumerate(objects):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick)
        top1 = labels[0]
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
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {out_path}")


detector = LlmdetDetector()
classifier = ZeroShotClassifier("coca", label_sets=("imagenet", "lvis"))
print(f"models ready (detector device={detector.device}, {len(detector.chunks)} chunks)")

for src in SOURCES:
    image = Image.open(src).convert("RGB")
    img_w, img_h = image.size
    t0 = time.perf_counter()
    # conf=0.25 — cùng ngưỡng script RF-DETR để so số box công bằng (criterion 3)
    detections = detector.detect(image, conf=0.25)
    detect_s = time.perf_counter() - t0
    kept, crops = [], []
    for det in detections:
        if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
            continue
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2, img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))
    print(f"\n{src.name}: detect {detect_s:.1f}s "
          f"(fell_back={detector.fell_back_to_cpu}), "
          f"{len(detections)} detections, {len(kept)} kept")
    stem = src.stem.replace(" ", "_")
    for label_set in ("imagenet", "lvis"):
        labels_per_crop = classifier.classify(crops, top_k=3, label_set=label_set)
        for det, labels in zip(kept, labels_per_crop):
            print(f"  [{label_set}] llmdet={det.label}({det.confidence:.2f}) "
                  f"-> {labels[0]['label']} ({labels[0]['score']:.2f})")
        annotate(image, list(zip(kept, labels_per_crop)),
                 DATA / f"{stem}_result_llmdet_coca_{label_set}.jpg")
```

- [ ] **Step 2: Chạy smoke (model + CoCa đã cache từ trước — vẫn để timeout 600000ms vì detect nhiều chunk chậm)**

```bash
PYTHONPATH=/Users/mac/workspaces/vlm_test/backend-2-stage uv run python /tmp/run_llmdet_coca.py 2>&1 | grep -v -i warning
```

Expected: 4 file `data/*_result_llmdet_coca_{imagenet,lvis}.jpg` được ghi; log in thời gian detect mỗi ảnh + nhãn từng box.

- [ ] **Step 3: Đối chiếu tiêu chí thành công của spec (đọc log + mở 2 ảnh `_lvis.jpg` xem bằng mắt)**

Checklist từ spec:
1. detect chạy không lỗi trên MPS (hoặc fallback CPU có log) — đọc dòng `fell_back=`.
2. Ảnh `image.png`: LLMDet bắt được ≥1 trong {alligator, camel, crab} (kỳ vọng cả 3) — RF-DETR trước đó mù cả 3.
3. Ảnh `image copy.png`: số box kept không ít hơn rõ rệt 60 (mức RF-DETR).
4. Ghi lại: giây/ảnh + số chunk (con số quyết định bước benchmark sau).
5. `uv run pytest tests/ -v` → 27 PASS.

Expected: cả 5 mục đạt. Nếu mục 2/3 fail: thử `conf=0.2` rồi chạy lại trước khi kết luận model kém.

- [ ] **Step 4: Commit (chỉ khi Task 3 phát sinh sửa adapter)**

```bash
git add benchmark/detector_llmdet.py
git commit -m "fix(benchmark): LLMDet adapter fixes from full smoke" || echo "nothing to commit"
```

- [ ] **Step 5: Báo cáo kết quả**

Tổng hợp: device, số chunk, giây/ảnh từng ảnh, có/không bắt được alligator-camel-crab, số box ảnh giao thông so với RF-DETR (60) — kèm khuyến nghị bước tiếp (cắm vào benchmark hay không) dựa trên tốc độ thực đo được.

---

## Self-Review (đã chạy)

**Spec coverage:** adapter cùng interface ✓ (Task 2 — `detect(image, conf=0.25)`, `fell_back_to_cpu`, `device`); chunking ≤256 token đo bằng tokenizer thật ✓ (Task 2 Step 1 `__init__` + Step 2 verify); NMS class-agnostic 0.7 hằng số module ✓ (Task 1); test thuần không model/mạng ✓ (Task 1 — fake tokenizer `word_count`); smoke 2 ảnh + giây/ảnh + số chunk ✓ (Task 3); tiêu chí thành công 1-5 của spec map vào Task 3 Step 3 ✓; ngoài phạm vi tôn trọng — không sửa run_benchmark/report/app, không fast mode ✓.

**Placeholder scan:** không còn TBD/TODO; mọi step có code/lệnh đầy đủ + expected output. Hai chỗ "nếu lỗi thì sửa theo ghi chú" là contingency có hướng dẫn cụ thể, không phải placeholder.

**Type consistency:** `pack_classes(names, token_len, budget)` dùng nhất quán Task 1/2; `class_agnostic_nms(dets, iou_thr)` khớp giữa test và `_detect`; `Detection(label, confidence, x1, y1, x2, y2)` khớp `detector.py`; `LlmdetDetector` expose đúng `device`/`fell_back_to_cpu`/`chunks`/`detect()` như Task 3 dùng.
