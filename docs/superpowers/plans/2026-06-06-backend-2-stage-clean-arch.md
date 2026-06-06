# Backend-2-Stage Clean Architecture Refactor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tổ chức lại `backend-2-stage/` theo chuẩn ai-clean-arch (feature-based, 5 layer) mà **không đổi bất kỳ hành vi nào**: API contract `/api/analyze` + `/health` giữ nguyên từng key, output benchmark giữ nguyên, 8 file test hiện có pass nguyên trạng (chỉ đổi import).

**Architecture:** Feature `analyze` (pipeline detect→classify) với domain/application/infrastructure/presentation/ai; feature `benchmark` (tooling offline) với application/infrastructure/presentation. Model weights/embeddings ra `artifacts/`, label files ra `artifacts/labels/`. DI bằng `dependency-injector`, config bằng `pydantic-settings`, log bằng `loguru`.

**Tech Stack:** Python 3.10+, FastAPI, uv, pytest (+pytest-asyncio mới), dependency-injector, loguru, pydantic-settings. Torch/ultralytics/open_clip/transformers giữ nguyên.

**Quy ước chung cho mọi task:**
- Mọi lệnh chạy từ `backend-2-stage/` trừ khi ghi khác.
- File **tracked** di chuyển bằng `git mv` (giữ history). File **gitignored** (`*.pt`, `models/`) di chuyển bằng `mv` thường.
- File mới viết Google docstring tiếng Việt. File chỉ di chuyển giữ nguyên nội dung, chỉ sửa đúng các dòng nêu trong task.
- `pyproject.toml` giữ `[tool.uv] package = false` — import kiểu `from src...` hoạt động nhờ cwd = project root (uvicorn, `python -m`, pytest qua `conftest.py` rỗng ở root đều thoả).
- Sau MỖI task: `uv run pytest -q` phải pass toàn bộ.

---

### Task 1: Dependencies + `src/core/` (config, logging)

**Files:**
- Modify: `backend-2-stage/pyproject.toml`
- Create: `backend-2-stage/src/__init__.py`, `backend-2-stage/src/core/__init__.py`
- Create: `backend-2-stage/src/core/config.py`
- Create: `backend-2-stage/src/core/logging.py`
- Create: `backend-2-stage/tests/test_core_config.py`

- [ ] **Step 1: Cài dependencies**

```bash
cd backend-2-stage
uv add loguru pydantic-settings dependency-injector
uv add --dev pytest-asyncio
```

- [ ] **Step 2: Bật asyncio_mode cho pytest**

Thêm vào cuối `pyproject.toml`:

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

- [ ] **Step 3: Viết test fail cho config**

Tạo `tests/test_core_config.py`:

```python
from src.core.config import PROJECT_ROOT, settings


def test_project_root_is_backend_2_stage():
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert PROJECT_ROOT.name == "backend-2-stage"


def test_artifact_dirs_derive_from_artifacts_dir():
    assert settings.weights_dir == settings.ARTIFACTS_DIR / "weights"
    assert settings.embeddings_dir == settings.ARTIFACTS_DIR / "embeddings"
    assert settings.labels_dir == settings.ARTIFACTS_DIR / "labels"


def test_pipeline_defaults_match_legacy_app():
    assert settings.DEFAULT_CONF == 0.25
    assert settings.DEFAULT_TOP_K == 3
```

- [ ] **Step 4: Chạy test, xác nhận fail**

Run: `uv run pytest tests/test_core_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 5: Tạo package + config + logging**

```bash
touch src/__init__.py src/core/__init__.py
```

Tạo `src/core/config.py`:

```python
"""Cấu hình tập trung cho service backend-2-stage.

Mọi đường dẫn artifacts (weights, embeddings, labels) và tham số mặc định
của pipeline đọc từ đây — không module nào tự hardcode đường dẫn.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/core/config.py -> src/core -> src -> backend-2-stage/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Biến cấu hình service, override được qua .env hoặc env var.

    Attributes:
        LOG_LEVEL (str): Mức log của loguru (INFO, DEBUG...).
        ARTIFACTS_DIR (Path): Thư mục chứa weights/embeddings/labels.
        BENCHMARK_DIR (Path): Thư mục data + results của benchmark.
        DEFAULT_CONF (float): Ngưỡng confidence mặc định của detector.
        DEFAULT_TOP_K (int): Số nhãn mặc định classifier trả về mỗi vật thể.
    """

    LOG_LEVEL: str = "INFO"
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    BENCHMARK_DIR: Path = PROJECT_ROOT / "benchmark"
    DEFAULT_CONF: float = 0.25
    DEFAULT_TOP_K: int = 3

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def weights_dir(self) -> Path:
        """Thư mục model weights (.pt, .safetensors) — gitignored."""
        return self.ARTIFACTS_DIR / "weights"

    @property
    def embeddings_dir(self) -> Path:
        """Thư mục cache text embeddings (.pt) — gitignored."""
        return self.ARTIFACTS_DIR / "embeddings"

    @property
    def labels_dir(self) -> Path:
        """Thư mục label files (.txt) — track trong git."""
        return self.ARTIFACTS_DIR / "labels"


settings = AppSettings()  # Singleton — mọi module import trực tiếp
```

Tạo `src/core/logging.py`:

```python
"""Cấu hình Loguru tập trung. Mọi module chỉ import logger từ đây."""

import sys

from loguru import logger

from src.core.config import settings


def setup_logging() -> None:
    """Khởi tạo sink và format. Chỉ chạy một lần khi import."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> - {message}"
        ),
        colorize=True,
    )


setup_logging()
# Dùng: from src.core.logging import logger
```

- [ ] **Step 6: Chạy test, xác nhận pass**

Run: `uv run pytest tests/test_core_config.py -v`
Expected: 3 PASS

- [ ] **Step 7: Chạy toàn bộ test cũ — vẫn pass**

Run: `uv run pytest -q`
Expected: tất cả pass (test cũ không đụng tới)

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml uv.lock src/ tests/test_core_config.py
git commit -m "feat(2stage): scaffold src/core (pydantic-settings config + loguru) per ai-clean-arch"
```

---

### Task 2: Domain layer — entities, interfaces, exceptions

**Files:**
- Create: `src/features/__init__.py`, `src/features/analyze/__init__.py`, `src/features/analyze/domain/__init__.py`, `src/features/analyze/domain/entities/__init__.py`, `src/features/analyze/domain/interfaces/__init__.py`
- Create: `src/features/analyze/domain/entities/detection.py`
- Create: `src/features/analyze/domain/entities/classified_object.py`
- Create: `src/features/analyze/domain/interfaces/detector.py`
- Create: `src/features/analyze/domain/interfaces/classifier.py`
- Create: `src/features/analyze/domain/interfaces/image_loader.py`
- Create: `src/features/analyze/domain/exceptions.py`
- Modify: `detector.py` (Detection chuyển sang import từ entity)
- Create: `tests/features/__init__.py`, `tests/features/analyze/__init__.py`, `tests/features/analyze/domain/__init__.py`, `tests/features/analyze/domain/test_entities.py`

Ghi chú thiết kế: domain dùng `PIL.Image` trong type hint của interface — đây là kiểu dữ liệu lõi của toàn service (như `datetime`), chấp nhận có chủ đích, không kéo theo framework nào.

- [ ] **Step 1: Viết test fail cho entities**

Tạo các `__init__.py` rỗng cho tests rồi tạo `tests/features/analyze/domain/test_entities.py`:

```python
from src.features.analyze.domain.entities.classified_object import ClassifiedObject
from src.features.analyze.domain.entities.detection import Detection


def test_detection_holds_pixel_coordinates():
    det = Detection(label="cat", confidence=0.9, x1=1, y1=2, x2=3, y2=4)
    assert (det.x1, det.y1, det.x2, det.y2) == (1, 2, 3, 4)


def test_classified_object_wraps_detection_with_labels():
    det = Detection(label="cat", confidence=0.9, x1=1, y1=2, x2=3, y2=4)
    obj = ClassifiedObject(detection=det, labels=[{"label": "tabby", "score": 0.8}])
    assert obj.detection is det
    assert obj.labels[0]["label"] == "tabby"
```

Run: `uv run pytest tests/features/analyze/domain/test_entities.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Tạo entities**

Tạo các `__init__.py` rỗng cho src. Tạo `src/features/analyze/domain/entities/detection.py`:

```python
"""Thực thể kết quả phát hiện vật thể (stage 1)."""

from dataclasses import dataclass


@dataclass
class Detection:
    """Một vật thể do detector phát hiện, toạ độ pixel tuyệt đối.

    Attributes:
        label (str): Nhãn thô từ detector.
        confidence (float): Độ tin cậy 0..1.
        x1 (int): Toạ độ trái.
        y1 (int): Toạ độ trên.
        x2 (int): Toạ độ phải.
        y2 (int): Toạ độ dưới.
    """

    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
```

Tạo `src/features/analyze/domain/entities/classified_object.py`:

```python
"""Thực thể vật thể đã qua stage 2 (zero-shot classify)."""

from dataclasses import dataclass

from src.features.analyze.domain.entities.detection import Detection


@dataclass
class ClassifiedObject:
    """Detection kèm top-k nhãn zero-shot của crop tương ứng.

    Attributes:
        detection (Detection): Box gốc từ stage 1.
        labels (list[dict]): Top-k {"label": str, "score": float} giảm dần
            theo score — giữ nguyên shape dict như API cũ (có chủ đích,
            tránh đổi contract của classifier mà benchmark cũng đang dùng).
    """

    detection: Detection
    labels: list[dict]
```

- [ ] **Step 3: Tạo interfaces + exceptions**

Tạo `src/features/analyze/domain/interfaces/detector.py`:

```python
"""Interface chuẩn cho mọi detector stage-1."""

import abc

from PIL import Image

from src.features.analyze.domain.entities.detection import Detection


class IDetector(abc.ABC):
    """Quy định chuẩn detect() mà mọi adapter detector phải theo."""

    @abc.abstractmethod
    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        """Phát hiện vật thể trong ảnh, trả box toạ độ pixel.

        Args:
            image (Image.Image): Ảnh RGB.
            conf (float): Ngưỡng confidence tối thiểu.

        Returns:
            list[Detection]: Các vật thể tìm thấy (rỗng nếu không có).
        """
        ...
```

Tạo `src/features/analyze/domain/interfaces/classifier.py`:

```python
"""Interface chuẩn cho mọi classifier stage-2 (zero-shot)."""

import abc

from PIL import Image


class IClassifier(abc.ABC):
    """Quy định chuẩn classify() cho zero-shot classifier."""

    @abc.abstractmethod
    def classify(
        self,
        crops: list[Image.Image],
        top_k: int = 3,
        label_set: str | None = None,
    ) -> list[list[dict]]:
        """Phân loại từng crop theo bộ nhãn cho trước.

        Args:
            crops (list[Image.Image]): Các crop vật thể.
            top_k (int): Số nhãn trả về mỗi crop.
            label_set (str | None): Bộ nhãn ("imagenet"/"lvis"/"coco"),
                None = bộ mặc định của classifier.

        Returns:
            list[list[dict]]: Mỗi crop một danh sách top_k
                {"label": str, "score": float} giảm dần theo score.
        """
        ...
```

Tạo `src/features/analyze/domain/interfaces/image_loader.py`:

```python
"""Interface nạp ảnh đầu vào từ URL hoặc base64."""

import abc

from PIL import Image


class IImageLoader(abc.ABC):
    """Quy định chuẩn load() cho mọi nguồn ảnh."""

    @abc.abstractmethod
    async def load(
        self,
        image_url: str | None = None,
        image_base64: str | None = None,
    ) -> Image.Image:
        """Nạp ảnh RGB từ URL hoặc chuỗi base64.

        Raises:
            ImageLoadError: Khi không tải hoặc giải mã được ảnh.
        """
        ...
```

Tạo `src/features/analyze/domain/exceptions.py`:

```python
"""Typed domain exceptions của feature analyze."""


class ImageLoadError(Exception):
    """Raise khi không tải hoặc giải mã được ảnh đầu vào."""
```

- [ ] **Step 4: detector.py dùng entity mới (re-export tương thích)**

Trong `detector.py`, xoá block dataclass `Detection` (từ `from dataclasses import dataclass` và toàn bộ `@dataclass class Detection: ...`) và thêm import — phần đầu file thành:

```python
"""Stage 1: YOLOE-26X prompt-free object detection."""

import torch
from PIL import Image
from ultralytics import YOLOE

from src.features.analyze.domain.entities.detection import Detection

WEIGHTS = "yoloe-26x-seg-pf.pt"


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"
```

(Phần class `YoloeDetector` giữ nguyên. `from detector import Detection` ở các file khác vẫn chạy nhờ re-export.)

- [ ] **Step 5: Chạy toàn bộ test**

Run: `uv run pytest -q`
Expected: tất cả pass (gồm 2 test mới)

- [ ] **Step 6: Commit**

```bash
git add src/features/ tests/features/ detector.py
git commit -m "feat(2stage): analyze domain layer (entities, interfaces, exceptions)"
```

---

### Task 3: `boxes.py` → `domain/services/box_rules.py`

**Files:**
- Move: `boxes.py` → `src/features/analyze/domain/services/box_rules.py` (nội dung giữ nguyên)
- Create: `src/features/analyze/domain/services/__init__.py`
- Modify: `app.py:23`, `test_pipeline.py:13`, `benchmark/run_benchmark.py:24`
- Move: `tests/test_boxes.py` → `tests/features/analyze/domain/services/test_box_rules.py`
- Create: `tests/features/analyze/domain/services/__init__.py`

- [ ] **Step 1: Di chuyển module (giữ history)**

```bash
mkdir -p src/features/analyze/domain/services
touch src/features/analyze/domain/services/__init__.py
git mv boxes.py src/features/analyze/domain/services/box_rules.py
```

- [ ] **Step 2: Sửa import ở 3 file đang dùng**

Cả 3 file có cùng dòng cũ:

```python
from boxes import covers_most_of_image, expand_and_clamp, is_too_small
```

Đổi thành:

```python
from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)
```

Áp cho: `app.py`, `test_pipeline.py`, `benchmark/run_benchmark.py`.

- [ ] **Step 3: Di chuyển test + sửa import**

```bash
mkdir -p tests/features/analyze/domain/services
touch tests/features/analyze/domain/services/__init__.py
git mv tests/test_boxes.py tests/features/analyze/domain/services/test_box_rules.py
```

Trong file test vừa chuyển, đổi dòng 1 `from boxes import ...` thành cùng import mới như Step 2.

- [ ] **Step 4: Chạy toàn bộ test**

Run: `uv run pytest -q`
Expected: tất cả pass

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor(2stage): boxes.py -> analyze/domain/services/box_rules.py"
```

---

### Task 4: `detector.py` → `ai/models/yoloe_detector.py` + `shared/utils/device.py` + weights vào `artifacts/`

**Files:**
- Create: `src/shared/__init__.py`, `src/shared/utils/__init__.py`, `src/shared/utils/device.py`
- Create: `src/features/analyze/ai/__init__.py`, `src/features/analyze/ai/models/__init__.py`
- Move: `detector.py` → `src/features/analyze/ai/models/yoloe_detector.py`
- Move (mv thường — gitignored): `yoloe-26x-seg-pf.pt` → `artifacts/weights/`
- Modify: `app.py`, `test_pipeline.py`, `check_detector.py`, `benchmark/run_benchmark.py:92`, `benchmark/detector_rfdetr.py:12`, `benchmark/detector_llmdet.py:17`, `tests/test_run_benchmark.py:9`, `tests/test_llmdet_chunking.py:6`

- [ ] **Step 1: Tạo shared/utils/device.py**

```bash
mkdir -p src/shared/utils
touch src/shared/__init__.py src/shared/utils/__init__.py
```

Tạo `src/shared/utils/device.py`:

```python
"""Tiện ích chọn device PyTorch — dùng chung cho analyze và benchmark."""

import torch


def pick_device() -> str:
    """Trả về "mps" nếu Metal GPU khả dụng, ngược lại "cpu"."""
    return "mps" if torch.backends.mps.is_available() else "cpu"
```

- [ ] **Step 2: Di chuyển weights + module detector**

```bash
mkdir -p artifacts/weights src/features/analyze/ai/models
touch src/features/analyze/ai/__init__.py src/features/analyze/ai/models/__init__.py
mv yoloe-26x-seg-pf.pt artifacts/weights/
git mv detector.py src/features/analyze/ai/models/yoloe_detector.py
```

- [ ] **Step 3: Sửa nội dung yoloe_detector.py**

Thay toàn bộ phần đầu file (đến hết `WEIGHTS`/`pick_device`) bằng:

```python
"""Stage 1: YOLOE-26X prompt-free object detection."""

from PIL import Image
from ultralytics import YOLOE

from src.core.config import settings
from src.features.analyze.domain.entities.detection import Detection
from src.features.analyze.domain.interfaces.detector import IDetector
from src.shared.utils.device import pick_device

WEIGHTS = settings.weights_dir / "yoloe-26x-seg-pf.pt"
```

Sửa khai báo class và dòng load model:

```python
class YoloeDetector(IDetector):
    """Loads YOLOE-26X-PF once; detect() returns pixel-coordinate boxes."""

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.model = YOLOE(str(WEIGHTS))
```

(Method `detect()` giữ nguyên từng dòng. Bỏ `import torch` vì không còn dùng trực tiếp.)

- [ ] **Step 4: Cập nhật 8 file import**

| File | Dòng cũ | Dòng mới |
|---|---|---|
| `app.py` | `from detector import YoloeDetector` | `from src.features.analyze.ai.models.yoloe_detector import YoloeDetector` |
| `test_pipeline.py` | `from detector import YoloeDetector` | như trên |
| `check_detector.py` | `from detector import YoloeDetector` | như trên |
| `benchmark/run_benchmark.py` (trong `make_detector`) | `from detector import YoloeDetector` | như trên |
| `benchmark/detector_rfdetr.py` | `from detector import Detection, pick_device` | `from src.features.analyze.domain.entities.detection import Detection`<br>`from src.shared.utils.device import pick_device` |
| `benchmark/detector_llmdet.py` | `from detector import Detection, pick_device` | như trên |
| `tests/test_run_benchmark.py` | `from detector import Detection` | `from src.features.analyze.domain.entities.detection import Detection` |
| `tests/test_llmdet_chunking.py` | `from detector import Detection` | như trên |

- [ ] **Step 5: Chạy toàn bộ test**

Run: `uv run pytest -q`
Expected: tất cả pass

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor(2stage): detector -> analyze/ai/models/yoloe_detector, weights -> artifacts/weights"
```

---

### Task 5: `classifier.py` → `ai/models/zero_shot_classifier.py` + labels/embeddings/siglip vào `artifacts/`

**Files:**
- Move: `classifier.py` → `src/features/analyze/ai/models/zero_shot_classifier.py`
- Move: `coco_classes.txt`, `lvis_classes.txt` → `artifacts/labels/` (`git mv`)
- Move (mv thường): `imagenet_text_embeddings.pt`, `lvis_text_embeddings.pt`, `text_embeddings_coca_coco.pt`, `text_embeddings_siglip_coco.pt` → `artifacts/embeddings/`; `models/siglip/` → `artifacts/weights/siglip/`
- Move: `benchmark/download_siglip.sh` → `scripts/download_siglip.sh`
- Modify: `.gitignore`, `app.py`, `test_pipeline.py`, `check_classifier.py`, `benchmark/run_benchmark.py:99`, `benchmark/coco_categories.py:11`, `benchmark/detector_llmdet.py:21`
- Move: `tests/test_classifier_config.py` → `tests/features/analyze/ai/test_zero_shot_classifier_config.py`
- Create: `tests/features/analyze/ai/__init__.py`

- [ ] **Step 1: Di chuyển asset + module**

```bash
mkdir -p artifacts/labels artifacts/embeddings scripts
git mv coco_classes.txt lvis_classes.txt artifacts/labels/
mv imagenet_text_embeddings.pt lvis_text_embeddings.pt \
   text_embeddings_coca_coco.pt text_embeddings_siglip_coco.pt artifacts/embeddings/
mv models/siglip artifacts/weights/siglip
rmdir models 2>/dev/null || true
git mv classifier.py src/features/analyze/ai/models/zero_shot_classifier.py
git mv benchmark/download_siglip.sh scripts/download_siglip.sh
```

- [ ] **Step 2: Sửa zero_shot_classifier.py — đường dẫn từ settings**

Đổi block import + hằng số (giữ nguyên docstring module đầu file và `MODELS`):

```python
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
```

(Xoá `from pathlib import Path`, dòng `_DIR = Path(__file__).parent`, và hàm `pick_device` local.)

Sửa các hằng số đường dẫn:

```python
# weights tải sẵn bằng scripts/download_siglip.sh; nếu không có thì hub tự tải
LOCAL_WEIGHTS = {
    "siglip": settings.weights_dir / "siglip" / "open_clip_model.safetensors",
}

LABEL_FILES = {
    "lvis": settings.labels_dir / "lvis_classes.txt",
    "coco": settings.labels_dir / "coco_classes.txt",
}
```

Sửa `cache_path`:

```python
def cache_path(model_key: str, label_set: str) -> Path:
    name = _LEGACY_CACHE_NAMES.get(
        (model_key, label_set), f"text_embeddings_{model_key}_{label_set}.pt"
    )
    return settings.embeddings_dir / name
```

(`cache_path` trả `Path` nên cần `from pathlib import Path` — giữ lại import này.)

Sửa khai báo class:

```python
class ZeroShotClassifier(IClassifier):
```

(Toàn bộ thân class và alias `CocaClassifier = ZeroShotClassifier` cuối file giữ nguyên.)

- [ ] **Step 3: Sửa scripts/download_siglip.sh**

Thay 3 chỗ `models/siglip` → `artifacts/weights/siglip`:

```bash
mkdir -p artifacts/weights/siglip
aria2c -x 16 -s 16 -k 1M --continue=true \
  -d artifacts/weights/siglip -o open_clip_model.safetensors \
  "https://huggingface.co/timm/ViT-SO400M-14-SigLIP-384/resolve/main/open_clip_model.safetensors"

echo "SigLIP weights ready: artifacts/weights/siglip/open_clip_model.safetensors"
```

(Dòng `cd "$(dirname "$0")/.."` giữ nguyên — scripts/ vẫn cách root đúng 1 cấp.)

- [ ] **Step 4: Cập nhật importers + đường dẫn label ở benchmark**

| File | Dòng cũ | Dòng mới |
|---|---|---|
| `app.py` | `from classifier import CocaClassifier` | `from src.features.analyze.ai.models.zero_shot_classifier import CocaClassifier` |
| `test_pipeline.py` | `from classifier import CocaClassifier` | như trên |
| `check_classifier.py` | `from classifier import CocaClassifier` | như trên |
| `benchmark/run_benchmark.py` (trong `make_classifier`) | `from classifier import ZeroShotClassifier` | `from src.features.analyze.ai.models.zero_shot_classifier import ZeroShotClassifier` |

`benchmark/coco_categories.py` — thay:

```python
COCO_CLASSES_FILE = Path(__file__).parent.parent / "coco_classes.txt"
```

bằng:

```python
from src.core.config import settings

COCO_CLASSES_FILE = settings.labels_dir / "coco_classes.txt"
```

`benchmark/detector_llmdet.py` — thay:

```python
LVIS_FILE = Path(__file__).parent.parent / "lvis_classes.txt"
```

bằng:

```python
from src.core.config import settings

LVIS_FILE = settings.labels_dir / "lvis_classes.txt"
```

- [ ] **Step 5: Di chuyển test + cập nhật .gitignore**

```bash
mkdir -p tests/features/analyze/ai
touch tests/features/analyze/ai/__init__.py
git mv tests/test_classifier_config.py tests/features/analyze/ai/test_zero_shot_classifier_config.py
```

Trong file test vừa chuyển, đổi dòng `from classifier import MODELS, cache_path, load_classnames, resolve_pretrained` thành:

```python
from src.features.analyze.ai.models.zero_shot_classifier import (
    MODELS,
    cache_path,
    load_classnames,
    resolve_pretrained,
)
```

Trong `backend-2-stage/.gitignore`, thay dòng `models/` bằng:

```
artifacts/weights/
artifacts/embeddings/
```

- [ ] **Step 6: Chạy toàn bộ test**

Run: `uv run pytest -q`
Expected: tất cả pass (test classifier config đọc label qua `settings.labels_dir` — file đã nằm đúng chỗ)

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor(2stage): classifier -> analyze/ai/models, labels+embeddings+siglip -> artifacts/"
```

---

### Task 6: Application layer — `AnalyzeImageUseCase` + `HttpImageLoader`

**Files:**
- Create: `src/features/analyze/application/__init__.py`, `src/features/analyze/application/use_cases/__init__.py`
- Create: `src/features/analyze/application/use_cases/analyze_image.py`
- Create: `src/features/analyze/infrastructure/__init__.py`, `src/features/analyze/infrastructure/http_image_loader.py`
- Create: `tests/features/analyze/application/__init__.py`, `tests/features/analyze/application/test_analyze_image.py`
- Create: `tests/features/analyze/infrastructure/__init__.py`, `tests/features/analyze/infrastructure/test_http_image_loader.py`

- [ ] **Step 1: Viết test fail cho use case**

Tạo `tests/features/analyze/application/test_analyze_image.py`:

```python
from PIL import Image

from src.features.analyze.application.use_cases.analyze_image import (
    AnalyzeImageCommand,
    AnalyzeImageUseCase,
)
from src.features.analyze.domain.entities.detection import Detection


class FakeDetector:
    """IDetector giả: trả đúng danh sách cho trước."""

    def __init__(self, detections):
        self.detections = detections

    def detect(self, image, conf=0.25):
        return self.detections


class FakeClassifier:
    """IClassifier giả: 'cat' cho mọi crop, ghi lại tham số nhận được."""

    def __init__(self):
        self.calls = []

    def classify(self, crops, top_k=3, label_set=None):
        self.calls.append((len(crops), top_k, label_set))
        return [[{"label": "cat", "score": 0.9}] for _ in crops]


def test_execute_filters_scene_and_tiny_boxes_then_classifies_rest():
    image = Image.new("RGB", (1000, 1000))
    dets = [
        Detection("scene", 0.9, 0, 0, 1000, 1000),  # phủ >90% ảnh -> loại
        Detection("tiny", 0.9, 0, 0, 10, 10),       # quá nhỏ -> loại
        Detection("ok", 0.9, 100, 100, 300, 300),   # giữ
    ]
    classifier = FakeClassifier()
    use_case = AnalyzeImageUseCase(detector=FakeDetector(dets), classifier=classifier)

    result = use_case.execute(
        AnalyzeImageCommand(image=image, top_k=2, label_set="lvis")
    )

    assert [r.detection.label for r in result] == ["ok"]
    assert result[0].labels == [{"label": "cat", "score": 0.9}]
    assert classifier.calls == [(1, 2, "lvis")]  # 1 crop, đúng top_k + label_set


def test_execute_with_no_detections_returns_empty_list():
    use_case = AnalyzeImageUseCase(
        detector=FakeDetector([]), classifier=FakeClassifier()
    )
    command = AnalyzeImageCommand(image=Image.new("RGB", (100, 100)))
    assert use_case.execute(command) == []
```

Run: `uv run pytest tests/features/analyze/application -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Tạo use case**

Tạo `src/features/analyze/application/use_cases/analyze_image.py`:

```python
"""Use Case điều phối pipeline 2 stage: detect -> lọc box -> classify."""

from dataclasses import dataclass

from PIL import Image

from src.core.logging import logger
from src.features.analyze.domain.entities.classified_object import ClassifiedObject
from src.features.analyze.domain.interfaces.classifier import IClassifier
from src.features.analyze.domain.interfaces.detector import IDetector
from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)


@dataclass
class AnalyzeImageCommand:
    """Input cho use case phân tích ảnh.

    Attributes:
        image (Image.Image): Ảnh RGB đầu vào.
        conf (float): Ngưỡng confidence detector.
        top_k (int): Số nhãn classifier trả về mỗi vật thể.
        label_set (str): Bộ nhãn zero-shot ("imagenet" | "lvis").
    """

    image: Image.Image
    conf: float = 0.25
    top_k: int = 3
    label_set: str = "imagenet"


@dataclass
class AnalyzeImageUseCase:
    """Thin orchestrator: detect -> box_rules lọc/crop -> classify.

    Attributes:
        detector (IDetector): Stage 1.
        classifier (IClassifier): Stage 2.
    """

    detector: IDetector
    classifier: IClassifier

    def execute(self, command: AnalyzeImageCommand) -> list[ClassifiedObject]:
        """Chạy pipeline trên một ảnh.

        Args:
            command (AnalyzeImageCommand): Ảnh + tham số pipeline.

        Returns:
            list[ClassifiedObject]: Vật thể đã lọc và phân loại
                (rỗng nếu không phát hiện gì).
        """
        detections = self.detector.detect(command.image, conf=command.conf)
        img_w, img_h = command.image.size

        kept, crops = [], []
        for det in detections:
            if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
                continue
            x1, y1, x2, y2 = expand_and_clamp(
                det.x1, det.y1, det.x2, det.y2, img_w, img_h
            )
            if is_too_small(x1, y1, x2, y2):
                continue
            kept.append(det)
            crops.append(command.image.crop((x1, y1, x2, y2)))

        labels_per_crop = self.classifier.classify(
            crops, top_k=command.top_k, label_set=command.label_set
        )
        logger.info(
            f"[AnalyzeImage] giữ {len(kept)}/{len(detections)} box sau bộ lọc"
        )
        return [
            ClassifiedObject(detection=det, labels=labels)
            for det, labels in zip(kept, labels_per_crop)
        ]
```

Run: `uv run pytest tests/features/analyze/application -v`
Expected: 2 PASS

- [ ] **Step 3: Viết test fail cho image loader**

Tạo `tests/features/analyze/infrastructure/test_http_image_loader.py`:

```python
import base64
import io

import pytest
from PIL import Image

from src.features.analyze.domain.exceptions import ImageLoadError
from src.features.analyze.infrastructure.http_image_loader import HttpImageLoader


def _png_base64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def test_load_decodes_data_url_base64():
    image = await HttpImageLoader().load(image_base64=_png_base64())
    assert image.size == (8, 8)
    assert image.mode == "RGB"


async def test_load_raises_typed_error_on_invalid_payload():
    with pytest.raises(ImageLoadError):
        await HttpImageLoader().load(image_base64="garbage-not-an-image")
```

Run: `uv run pytest tests/features/analyze/infrastructure -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 4: Tạo HttpImageLoader**

Tạo `src/features/analyze/infrastructure/http_image_loader.py`:

```python
"""Nạp ảnh từ URL (httpx) hoặc base64 — hiện thực IImageLoader."""

import base64
import io

import httpx
from PIL import Image

from src.features.analyze.domain.exceptions import ImageLoadError
from src.features.analyze.domain.interfaces.image_loader import IImageLoader


class HttpImageLoader(IImageLoader):
    """Tải và giải mã ảnh đầu vào thành PIL RGB."""

    async def load(
        self,
        image_url: str | None = None,
        image_base64: str | None = None,
    ) -> Image.Image:
        """Nạp ảnh từ URL (ưu tiên) hoặc base64.

        Raises:
            ImageLoadError: Mạng lỗi, HTTP lỗi, hoặc bytes không phải ảnh.
        """
        try:
            if image_url:
                async with httpx.AsyncClient(
                    timeout=20.0, follow_redirects=True
                ) as client:
                    r = await client.get(image_url)
                    r.raise_for_status()
                raw = r.content
            else:
                raw = base64.b64decode(image_base64.split(",")[-1])
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            raise ImageLoadError(str(e)) from e
```

Run: `uv run pytest tests/features/analyze/infrastructure -v`
Expected: 2 PASS

- [ ] **Step 5: Chạy toàn bộ test + commit**

```bash
uv run pytest -q
git add src/features/analyze/application src/features/analyze/infrastructure tests/features/analyze/
git commit -m "feat(2stage): AnalyzeImageUseCase + HttpImageLoader with unit tests"
```

---

### Task 7: Presentation layer + `src/main.py`, xoá `app.py`

**Files:**
- Create: `src/features/analyze/presentation/__init__.py`, `.../presentation/controllers/__init__.py`, `.../presentation/presenters/__init__.py`
- Create: `src/features/analyze/presentation/presenters/http_analyze_presenter.py`
- Create: `src/features/analyze/presentation/presenters/image_annotator.py`
- Create: `src/features/analyze/presentation/controllers/http_analyze_controller.py`
- Create: `src/features/analyze/presentation/di_container.py`
- Create: `src/main.py`
- Delete: `app.py` (toàn bộ nội dung đã được tách vào các file trên)
- Create: `tests/features/analyze/presentation/__init__.py`, `tests/features/analyze/presentation/test_http_analyze_controller.py`

- [ ] **Step 1: Viết test fail cho controller (DI override, không load model thật)**

Tạo `tests/features/analyze/presentation/test_http_analyze_controller.py`:

```python
import base64
import io

from dependency_injector import providers
from fastapi.testclient import TestClient
from PIL import Image

from src.features.analyze.domain.entities.detection import Detection


class FakeDetector:
    """Thay YoloeDetector — không load model 165MB trong test."""

    device = "cpu"

    def detect(self, image, conf=0.25):
        return [Detection("ok", 0.9, 10, 10, 60, 60)]


class FakeClassifier:
    def classify(self, crops, top_k=3, label_set=None):
        return [[{"label": "cat", "score": 0.9}] for _ in crops]


def make_client() -> TestClient:
    from src.main import app, container

    container.detector.override(providers.Singleton(FakeDetector))
    container.classifier.override(providers.Singleton(FakeClassifier))
    return TestClient(app)


def _b64_image() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "blue").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_analyze_returns_legacy_contract():
    client = make_client()
    with client:
        resp = client.post("/api/analyze", json={"image_base64": _b64_image()})
    body = resp.json()
    assert resp.status_code == 200
    assert body["success"] is True
    obj = body["objects"][0]
    assert obj["bbox"] == {"x1": 10, "y1": 10, "x2": 60, "y2": 60}
    assert obj["yoloe_label"] == "ok"
    assert obj["confidence"] == 0.9
    assert obj["imagenet_labels"] == [{"label": "cat", "score": 0.9}]
    assert body["result_image_base64"].startswith("data:image/jpeg;base64,")


def test_analyze_requires_an_image_source():
    client = make_client()
    with client:
        resp = client.post("/api/analyze", json={})
    assert resp.status_code == 400


def test_health_reports_device():
    client = make_client()
    with client:
        assert client.get("/health").json() == {"status": "ok", "device": "cpu"}
```

Run: `uv run pytest tests/features/analyze/presentation -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.main'`

- [ ] **Step 2: Tạo presenter (schemas + chuyển đổi entity→JSON)**

Tạo `src/features/analyze/presentation/presenters/http_analyze_presenter.py`:

```python
"""Pydantic schemas + chuyển đổi entity -> JSON cho API analyze.

Giữ nguyên 100% contract cũ: key "yoloe_label", "imagenet_labels"
(kể cả khi label_set là lvis — tên key là contract, không đổi).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.features.analyze.domain.entities.classified_object import ClassifiedObject


class AnalyzeRequest(BaseModel):
    """Body của POST /api/analyze.

    Attributes:
        image_url (str | None): URL ảnh (ưu tiên nếu có cả hai).
        image_base64 (str | None): Ảnh base64 (chấp nhận data-URL).
        conf (float): Ngưỡng confidence detector.
        top_k (int): Số nhãn mỗi vật thể.
        labels (str): Bộ nhãn zero-shot.
    """

    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    conf: float = Field(default=0.25, ge=0.01, le=0.99)
    top_k: int = Field(default=3, ge=1, le=10)
    labels: Literal["imagenet", "lvis"] = "imagenet"


def present_objects(objects: list[ClassifiedObject]) -> list[dict]:
    """ClassifiedObject -> dict đúng từng key như API cũ."""
    return [
        {
            "bbox": {
                "x1": o.detection.x1,
                "y1": o.detection.y1,
                "x2": o.detection.x2,
                "y2": o.detection.y2,
            },
            "yoloe_label": o.detection.label,
            "confidence": round(o.detection.confidence, 3),
            "imagenet_labels": o.labels,
        }
        for o in objects
    ]
```

- [ ] **Step 3: Tạo image_annotator (move `_annotate` từ app.py)**

Tạo `src/features/analyze/presentation/presenters/image_annotator.py` — copy nguyên văn `COLORS_BGR` (app.py:30-36) và hàm `_annotate` (app.py:93-128), chỉ đổi tên hàm và thêm docstring:

```python
"""Vẽ bounding box + nhãn top-1 lên ảnh, xuất JPEG base64 data-URL."""

import base64

import cv2
import numpy as np
from PIL import Image

COLORS_BGR = [
    (0, 200, 0),
    (60, 90, 230),
    (0, 180, 200),
    (0, 140, 255),
    (160, 60, 200),
]


def annotate(image: Image.Image, objects: list[dict]) -> str:
    """Vẽ box; nhãn = top-1 của imagenet_labels + score.

    Args:
        image (Image.Image): Ảnh gốc RGB.
        objects (list[dict]): Output của present_objects().

    Returns:
        str: data-URL JPEG base64.
    """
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
```

- [ ] **Step 4: Tạo DI container**

Tạo `src/features/analyze/presentation/di_container.py`:

```python
"""Dependency Injection container cho feature analyze."""

from dependency_injector import containers, providers

from src.features.analyze.ai.models.yoloe_detector import YoloeDetector
from src.features.analyze.ai.models.zero_shot_classifier import ZeroShotClassifier
from src.features.analyze.application.use_cases.analyze_image import (
    AnalyzeImageUseCase,
)
from src.features.analyze.infrastructure.http_image_loader import HttpImageLoader


class AnalyzeContainer(containers.DeclarativeContainer):
    """Vòng đời thành phần: model nặng = Singleton, use case = Factory."""

    detector = providers.Singleton(YoloeDetector)
    classifier = providers.Singleton(
        ZeroShotClassifier, label_sets=("imagenet", "lvis")
    )
    image_loader = providers.Singleton(HttpImageLoader)
    analyze_use_case = providers.Factory(
        AnalyzeImageUseCase, detector=detector, classifier=classifier
    )
```

- [ ] **Step 5: Tạo controller**

Tạo `src/features/analyze/presentation/controllers/http_analyze_controller.py`:

```python
"""Router FastAPI cho 2-stage analyze API — contract cũ giữ nguyên."""

import asyncio
from functools import partial

from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends, HTTPException

from src.features.analyze.application.use_cases.analyze_image import (
    AnalyzeImageCommand,
    AnalyzeImageUseCase,
)
from src.features.analyze.domain.exceptions import ImageLoadError
from src.features.analyze.domain.interfaces.image_loader import IImageLoader
from src.features.analyze.presentation.di_container import AnalyzeContainer
from src.features.analyze.presentation.presenters.http_analyze_presenter import (
    AnalyzeRequest,
    present_objects,
)
from src.features.analyze.presentation.presenters.image_annotator import annotate

router = APIRouter()


@router.get("/health")
@inject
async def health(detector=Depends(Provide[AnalyzeContainer.detector])):
    """Trạng thái service + device detector đang dùng."""
    return {"status": "ok", "device": detector.device}


@router.post("/api/analyze")
@inject
async def analyze(
    request: AnalyzeRequest,
    use_case: AnalyzeImageUseCase = Depends(
        Provide[AnalyzeContainer.analyze_use_case]
    ),
    image_loader: IImageLoader = Depends(Provide[AnalyzeContainer.image_loader]),
):
    """Parse request -> load ảnh -> use case -> JSON + ảnh annotate."""
    if not request.image_url and not request.image_base64:
        raise HTTPException(
            status_code=400, detail="Provide image_url or image_base64"
        )
    try:
        image = await image_loader.load(request.image_url, request.image_base64)
    except ImageLoadError as e:
        raise HTTPException(status_code=400, detail=f"Cannot load image: {e}")

    try:
        command = AnalyzeImageCommand(
            image=image,
            conf=request.conf,
            top_k=request.top_k,
            label_set=request.labels,
        )
        objects = await asyncio.get_event_loop().run_in_executor(
            None, partial(use_case.execute, command)
        )
        if not objects:
            return {"success": False, "objects": [], "error": "No detections found"}
        presented = present_objects(objects)
        return {
            "success": True,
            "objects": presented,
            "result_image_base64": annotate(image, presented),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 6: Tạo src/main.py + xoá app.py**

Tạo `src/main.py`:

```python
"""Khởi tạo FastAPI app: wire DI container, nạp model lúc startup."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.logging import logger
from src.features.analyze.presentation.controllers import http_analyze_controller
from src.features.analyze.presentation.di_container import AnalyzeContainer

container = AnalyzeContainer()
container.wire(modules=[http_analyze_controller])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp trước detector + classifier (Singleton) để request đầu không chờ."""
    detector = container.detector()
    container.classifier()
    logger.info(f"Models loaded (device={detector.device}).")
    yield


app = FastAPI(lifespan=lifespan)
app.container = container
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(http_analyze_controller.router)
```

```bash
git rm app.py
```

- [ ] **Step 7: Chạy test controller + toàn bộ test**

Run: `uv run pytest tests/features/analyze/presentation -v`
Expected: 3 PASS

Run: `uv run pytest -q`
Expected: tất cả pass

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "feat(2stage): presentation layer + DI container + src/main.py, remove app.py"
```

---

### Task 8: Feature `benchmark` — di chuyển vào `src/features/benchmark/`

**Files:**
- Create: `src/features/benchmark/__init__.py`, `.../application/__init__.py`, `.../infrastructure/__init__.py`, `.../presentation/__init__.py`
- Move: `benchmark/run_benchmark.py` → `src/features/benchmark/application/run_benchmark.py`
- Move: `benchmark/coco_categories.py` → `src/features/benchmark/infrastructure/coco_categories.py`
- Move: `benchmark/download_coco.py` → `src/features/benchmark/infrastructure/download_coco.py`
- Move: `benchmark/report.py` → `src/features/benchmark/presentation/report.py`
- Move: `benchmark/detector_llmdet.py` → `src/features/analyze/ai/models/llmdet_detector.py`
- Move: `benchmark/detector_rfdetr.py` → `src/features/analyze/ai/models/rfdetr_detector.py`
- Delete: `benchmark/__init__.py` (thư mục `benchmark/` chỉ còn `data/` + `results/` — giữ nguyên vị trí để không phá đường dẫn trong REPORT.md đã commit)
- Move tests: `tests/test_run_benchmark.py`, `tests/test_report.py`, `tests/test_coco_categories.py` → `tests/features/benchmark/`; `tests/test_llmdet_chunking.py` → `tests/features/analyze/ai/`

- [ ] **Step 1: Di chuyển module**

```bash
mkdir -p src/features/benchmark/application src/features/benchmark/infrastructure src/features/benchmark/presentation
touch src/features/benchmark/__init__.py \
      src/features/benchmark/application/__init__.py \
      src/features/benchmark/infrastructure/__init__.py \
      src/features/benchmark/presentation/__init__.py
git mv benchmark/run_benchmark.py src/features/benchmark/application/run_benchmark.py
git mv benchmark/coco_categories.py src/features/benchmark/infrastructure/coco_categories.py
git mv benchmark/download_coco.py src/features/benchmark/infrastructure/download_coco.py
git mv benchmark/report.py src/features/benchmark/presentation/report.py
git mv benchmark/detector_llmdet.py src/features/analyze/ai/models/llmdet_detector.py
git mv benchmark/detector_rfdetr.py src/features/analyze/ai/models/rfdetr_detector.py
git rm benchmark/__init__.py
```

- [ ] **Step 2: Sửa run_benchmark.py**

Các thay đổi trong `src/features/benchmark/application/run_benchmark.py`:

1. Docstring Usage (3 dòng lệnh) — đổi `-m benchmark.run_benchmark` thành `-m src.features.benchmark.application.run_benchmark`.

2. Import block — thay:

```python
from benchmark.coco_categories import CATEGORY_IDS, NAME_TO_CATEGORY_ID
```

bằng:

```python
from src.core.config import PROJECT_ROOT, settings
from src.features.benchmark.infrastructure.coco_categories import (
    CATEGORY_IDS,
    NAME_TO_CATEGORY_ID,
)
```

(dòng `from src.features.analyze.domain.services.box_rules import ...` đã đúng từ Task 3.)

3. Hằng số đường dẫn — thay:

```python
DATA_DIR = Path(__file__).parent / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
RESULTS_DIR = Path(__file__).parent / "results"
```

bằng:

```python
DATA_DIR = settings.BENCHMARK_DIR / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
RESULTS_DIR = settings.BENCHMARK_DIR / "results"
```

4. Trong `make_detector` — thay `from benchmark.detector_rfdetr import RfDetrDetector` bằng:

```python
from src.features.analyze.ai.models.rfdetr_detector import RfDetrDetector
```

5. Trong `run_parent` — thay lệnh subprocess:

```python
        proc = subprocess.run(
            [sys.executable, "-m",
             "src.features.benchmark.application.run_benchmark",
             "--task", task,
             "--num-images", str(num_images), "--conf", str(conf)],
            cwd=PROJECT_ROOT,
        )
```

(cũ: `"-m", "benchmark.run_benchmark"` và `cwd=Path(__file__).parent.parent`.)

6. Trong `main()` — thay thông báo thiếu data:

```python
        sys.exit("Thiếu data. Chạy: uv run python -m src.features.benchmark.infrastructure.download_coco")
```

- [ ] **Step 3: Sửa download_coco.py và report.py**

`src/features/benchmark/infrastructure/download_coco.py`:
- Docstring: `benchmark/data/` → `benchmark/data/ (cấu hình qua settings.BENCHMARK_DIR)`; Usage → `uv run python -m src.features.benchmark.infrastructure.download_coco [--num-images 300]`
- Thay:

```python
DATA_DIR = Path(__file__).parent / "data"
```

bằng:

```python
from src.core.config import settings

DATA_DIR = settings.BENCHMARK_DIR / "data"
```

`src/features/benchmark/presentation/report.py`:
- Docstring Usage → `uv run python -m src.features.benchmark.presentation.report`
- Thay:

```python
RESULTS_DIR = Path(__file__).parent / "results"
```

bằng:

```python
from src.core.config import settings

RESULTS_DIR = settings.BENCHMARK_DIR / "results"
```

(nếu `Path` không còn chỗ nào dùng trong file thì bỏ `from pathlib import Path`.)

- [ ] **Step 4: Hai adapter implement IDetector**

Trong `src/features/analyze/ai/models/rfdetr_detector.py` và `llmdet_detector.py`, thêm import:

```python
from src.features.analyze.domain.interfaces.detector import IDetector
```

và đổi khai báo class:

```python
class RfDetrDetector(IDetector):
```

```python
class LlmdetDetector(IDetector):
```

(Giữ nguyên tên class hiện có trong `llmdet_detector.py` — kiểm tra tên thật bằng `grep -n "^class" src/features/analyze/ai/models/llmdet_detector.py` trước khi sửa; chỉ thêm `(IDetector)` vào class detector chính, các hàm thuần `pack_classes`/`class_agnostic_nms`/`iomin_suppress` giữ nguyên.)

- [ ] **Step 5: Di chuyển + sửa tests**

```bash
mkdir -p tests/features/benchmark
touch tests/features/benchmark/__init__.py
git mv tests/test_run_benchmark.py tests/features/benchmark/test_run_benchmark.py
git mv tests/test_report.py tests/features/benchmark/test_report.py
git mv tests/test_coco_categories.py tests/features/benchmark/test_coco_categories.py
git mv tests/test_llmdet_chunking.py tests/features/analyze/ai/test_llmdet_chunking.py
```

Sửa import đầu file:

| File | Dòng cũ | Dòng mới |
|---|---|---|
| `test_run_benchmark.py` | `from benchmark.run_benchmark import (...)` | `from src.features.benchmark.application.run_benchmark import (...)` (giữ nguyên danh sách tên) |
| `test_report.py` | `from benchmark.report import build_report` | `from src.features.benchmark.presentation.report import build_report` |
| `test_coco_categories.py` | `from benchmark.coco_categories import (...)` | `from src.features.benchmark.infrastructure.coco_categories import (...)` |
| `test_llmdet_chunking.py` | `from benchmark.detector_llmdet import (...)` | `from src.features.analyze.ai.models.llmdet_detector import (...)` |

- [ ] **Step 6: Chạy test + smoke CLI**

Run: `uv run pytest -q`
Expected: tất cả pass

Run: `uv run python -m src.features.benchmark.application.run_benchmark --help`
Expected: in usage, exit 0

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor(2stage): benchmark -> src/features/benchmark, adapters -> analyze/ai/models"
```

---

### Task 9: `scripts/`, README, kiểm tra cuối

**Files:**
- Move: `check_detector.py`, `check_classifier.py`, `test_pipeline.py` → `scripts/` (đổi tên `test_pipeline.py` → `scripts/check_pipeline.py` để pytest không nhặt nhầm)
- Modify: `README.md` (root repo) — section Backend 2-Stage + Cấu trúc thư mục

- [ ] **Step 1: Di chuyển scripts**

```bash
git mv check_detector.py scripts/check_detector.py
git mv check_classifier.py scripts/check_classifier.py
git mv test_pipeline.py scripts/check_pipeline.py
```

(Import bên trong 3 file đã được cập nhật ở Task 3/4/5 — không sửa gì thêm. Chạy từ root: `uv run python scripts/check_pipeline.py`.)

- [ ] **Step 2: Cập nhật README.md (root)**

Trong section "🔬 Backend 2-Stage", thay lệnh chạy:

```bash
cd backend-2-stage
uv sync
uv run uvicorn src.main:app --host 0.0.0.0 --port 8002
```

Thay mô tả bước chạy đầu tiên: weights nằm ở `artifacts/weights/`, embeddings cache ở `artifacts/embeddings/`.

Trong section "🛠 Cấu trúc thư mục" thêm:

```markdown
- `/backend-2-stage`: Service 2-stage theo AI Clean Architecture:
  - `src/core/` — config (pydantic-settings) + logging (loguru)
  - `src/features/analyze/` — domain / application / infrastructure / presentation / ai
  - `src/features/benchmark/` — benchmark COCO offline
  - `artifacts/` — model weights, embeddings cache, label files
  - `scripts/` — check_detector, check_classifier, check_pipeline, download_siglip
```

- [ ] **Step 3: Kiểm tra cuối toàn bộ**

```bash
uv run pytest -q                      # tất cả pass
uv run python -c "import src.main"    # import sạch, không load model
uv run python -m src.features.benchmark.presentation.report  # sinh lại REPORT.md từ metrics.json cũ — diff phải rỗng
git diff --stat benchmark/results/REPORT.md   # expected: không có thay đổi
```

- [ ] **Step 4: Smoke test server thật (tuỳ chọn, cần ~5GB RAM)**

```bash
uv run uvicorn src.main:app --port 8002 &
sleep 60 && curl -s localhost:8002/health
# Expected: {"status":"ok","device":"mps"}
kill %1
```

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor(2stage): scripts/ + README for clean-arch layout"
```

---

## Tiêu chí hoàn thành

1. `uv run pytest -q` pass toàn bộ (≥ số test trước refactor + các test mới).
2. `POST /api/analyze` trả JSON giống từng key so với trước (test contract Task 7).
3. `uv run python -m src.features.benchmark.presentation.report` tái sinh REPORT.md không đổi.
4. Không còn file .py nào ở root `backend-2-stage/` ngoài `conftest.py`.
5. Không file nào ngoài `src/features/analyze/ai/` import ultralytics/open_clip/transformers (kiểm bằng `grep -rn "ultralytics\|open_clip\|transformers" src/ --include="*.py" | grep -v "ai/models"` — chỉ được rỗng).
