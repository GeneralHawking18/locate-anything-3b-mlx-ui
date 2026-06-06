# Backend-1-Stage (rename + Clean Architecture) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đổi tên `backend/` → `backend-1-stage/` và tổ chức lại theo chuẩn ai-clean-arch, giữ nguyên hành vi API `POST /api/locate` (model MLX LocateAnything-3B).

**Architecture:** Một feature duy nhất `locate`: domain (entity `LocatedObject`, parser `<ref>/<box>` thuần), application (`LocateObjectsUseCase`), infrastructure (`HttpImageLoader`), presentation (controller/presenter/DI), ai/providers (`MlxVlmEngine` — mọi import mlx_vlm nhốt tại đây). Weights 7GB chuyển vào `artifacts/local_model/`.

**Tech Stack:** Python 3.10+, FastAPI, uv, mlx-vlm (fork beshkenadze), loguru, pydantic-settings, dependency-injector, pytest (+pytest-asyncio).

**Quy ước chung cho mọi task:**
- Mọi lệnh chạy từ `backend-1-stage/` trừ khi ghi rõ (Task 1 chạy từ root repo).
- File mới: Google docstring tiếng Việt. Logic port từ `app.py` giữ **nguyên văn từng dòng hành vi**.
- ⚠️ Lưu ý parser: code cũ unpack regex group theo thứ tự `xmin, ymin, xmax, ymax` dù docstring cũ ghi `<ymin><xmin>...` — **giữ nguyên theo CODE** (hành vi đang chạy đúng với frontend), không "sửa" theo docstring.
- Sau mỗi task có test: `uv run pytest -q` phải pass.

---

### Task 1: Đổi tên thư mục + cập nhật tham chiếu

**Files:**
- Move: `backend/` → `backend-1-stage/` (toàn bộ)
- Modify: `.gitignore` (root), `docker-compose.yml`, `README.md`, `backend-1-stage/pyproject.toml`

- [ ] **Step 1: git mv (chạy từ root repo)**

```bash
cd /Users/mac/workspaces/vlm_test
git mv backend backend-1-stage
```

(`local_model/` 7GB nằm trong gitignore nên `git mv` chỉ đụng file tracked; thư mục vật lý đi theo tự động.)

- [ ] **Step 2: Sửa .gitignore root**

Thay dòng:

```
backend/local_model/
```

bằng:

```
backend-1-stage/local_model/
```

- [ ] **Step 3: Sửa docker-compose.yml**

Thay `context: ./backend` bằng `context: ./backend-1-stage` (service `backend`, dòng 6).

- [ ] **Step 4: Sửa README.md**

Thay mọi tham chiếu thư mục: `cd backend` → `cd backend-1-stage` (Bước 1 và Bước 2), `- /backend:` → `- /backend-1-stage:` trong section Cấu trúc thư mục.

- [ ] **Step 5: Đổi tên project trong pyproject.toml**

`backend-1-stage/pyproject.toml`: `name = "backend-mlx"` → `name = "backend-1-stage"`.

- [ ] **Step 6: Xác nhận service còn chạy được**

```bash
cd backend-1-stage
uv sync
uv run python -c "import app; print('ok')"
```

Expected: in `ok` (chỉ import, chưa load model).

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor: rename backend -> backend-1-stage, update compose + README"
```

---

### Task 2: Dependencies + `src/core/` (config, logging)

**Files:**
- Modify: `backend-1-stage/pyproject.toml`
- Create: `backend-1-stage/conftest.py` (rỗng — đưa root vào sys.path cho pytest)
- Create: `src/__init__.py`, `src/core/__init__.py`, `src/core/config.py`, `src/core/logging.py`
- Create: `tests/__init__.py`, `tests/test_core_config.py`

- [ ] **Step 1: Cài dependencies**

```bash
uv add loguru pydantic-settings dependency-injector
uv add --dev pytest pytest-asyncio
```

Thêm vào cuối `pyproject.toml`:

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
```

Thêm vào dưới `[build-system]` (giống backend-2-stage, để uv không cần build package):

```toml
[tool.uv]
package = false
```

(Lưu ý: `pyproject.toml` này đã có sẵn `[tool.uv] dev-dependencies` — gộp `package = false` vào đúng block `[tool.uv]` hiện có, không tạo block trùng.)

- [ ] **Step 2: Viết test fail cho config**

```bash
mkdir -p tests
touch conftest.py tests/__init__.py
```

Tạo `tests/test_core_config.py`:

```python
from src.core.config import PROJECT_ROOT, settings


def test_project_root_is_backend_1_stage():
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert PROJECT_ROOT.name == "backend-1-stage"


def test_model_path_points_to_artifacts():
    assert settings.MODEL_PATH == PROJECT_ROOT / "artifacts" / "local_model"


def test_generation_defaults_match_legacy_app():
    assert settings.MAX_TOKENS == 512
```

Run: `uv run pytest tests/test_core_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 3: Tạo config + logging**

```bash
mkdir -p src/core
touch src/__init__.py src/core/__init__.py
```

Tạo `src/core/config.py`:

```python
"""Cấu hình tập trung cho service backend-1-stage (MLX LocateAnything-3B)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/core/config.py -> src/core -> src -> backend-1-stage/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Biến cấu hình service, override được qua .env hoặc env var.

    Attributes:
        LOG_LEVEL (str): Mức log loguru.
        MODEL_PATH (Path): Thư mục weights MLX (mặc định artifacts/local_model).
        MAX_TOKENS (int): Giới hạn token sinh ra mỗi lần infer.
    """

    LOG_LEVEL: str = "INFO"
    MODEL_PATH: Path = PROJECT_ROOT / "artifacts" / "local_model"
    MAX_TOKENS: int = 512

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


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

- [ ] **Step 4: Chạy test, xác nhận pass**

Run: `uv run pytest tests/test_core_config.py -v`
Expected: 3 PASS

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat(1stage): scaffold src/core (config + logging) per ai-clean-arch"
```

---

### Task 3: Domain layer — entity + parser `<ref>/<box>` + interfaces

**Files:**
- Create: `src/features/__init__.py`, `src/features/locate/__init__.py`, `src/features/locate/domain/__init__.py`, `.../domain/entities/__init__.py`, `.../domain/interfaces/__init__.py`, `.../domain/services/__init__.py`
- Create: `src/features/locate/domain/entities/located_object.py`
- Create: `src/features/locate/domain/services/ref_box_parser.py`
- Create: `src/features/locate/domain/interfaces/vlm_engine.py`
- Create: `src/features/locate/domain/interfaces/image_loader.py`
- Create: `src/features/locate/domain/exceptions.py`
- Create: `tests/features/__init__.py`, `tests/features/locate/__init__.py`, `tests/features/locate/domain/__init__.py`, `tests/features/locate/domain/test_ref_box_parser.py`

- [ ] **Step 1: Viết test fail cho parser (logic giá trị nhất của service — trước giờ chưa có test)**

Tạo `tests/features/locate/domain/test_ref_box_parser.py`:

```python
from src.features.locate.domain.services.ref_box_parser import parse_ref_boxes


def test_single_ref_single_box():
    out = "<ref>cat</ref><box><100><200><300><400></box>"
    objs = parse_ref_boxes(out, prompt="find: cat")
    assert len(objs) == 1
    o = objs[0]
    # giữ nguyên thứ tự unpack của code cũ: group1->xmin, group2->ymin...
    assert (o.label, o.xmin, o.ymin, o.xmax, o.ymax) == ("cat", 100, 200, 300, 400)
    assert o.confidence is None


def test_one_ref_many_boxes_share_label():
    out = "<ref>dog</ref><box><1><2><3><4></box><box><5><6><7><8></box>"
    objs = parse_ref_boxes(out, prompt="p")
    assert [o.label for o in objs] == ["dog", "dog"]


def test_many_ref_box_pairs_match_nearest_preceding_ref():
    out = ("<ref>cat</ref><box><1><2><3><4></box>"
           "<ref>dog</ref><box><5><6><7><8></box>")
    objs = parse_ref_boxes(out, prompt="p")
    assert [o.label for o in objs] == ["cat", "dog"]


def test_no_ref_falls_back_to_prompt_truncated_40():
    prompt = "x" * 60
    objs = parse_ref_boxes("<box><1><2><3><4></box>", prompt=prompt)
    assert objs[0].label == "x" * 40


def test_empty_prompt_falls_back_to_object():
    objs = parse_ref_boxes("<box><1><2><3><4></box>", prompt="")
    assert objs[0].label == "object"


def test_empty_ref_label_falls_back_to_prompt():
    objs = parse_ref_boxes("<ref></ref><box><1><2><3><4></box>", prompt="cat")
    assert objs[0].label == "cat"


def test_no_boxes_returns_empty():
    assert parse_ref_boxes("no boxes here", prompt="p") == []
```

Run: `uv run pytest tests/features/locate -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Tạo entity**

```bash
mkdir -p src/features/locate/domain/entities src/features/locate/domain/interfaces src/features/locate/domain/services
touch src/features/__init__.py src/features/locate/__init__.py \
      src/features/locate/domain/__init__.py \
      src/features/locate/domain/entities/__init__.py \
      src/features/locate/domain/interfaces/__init__.py \
      src/features/locate/domain/services/__init__.py
mkdir -p tests/features/locate/domain
touch tests/features/__init__.py tests/features/locate/__init__.py tests/features/locate/domain/__init__.py
```

Tạo `src/features/locate/domain/entities/located_object.py`:

```python
"""Thực thể vật thể do VLM định vị, toạ độ trên lưới 1000x1000."""

from dataclasses import dataclass


@dataclass
class LocatedObject:
    """Một vật thể model trả về qua tag <box>.

    Thứ tự field giữ nguyên như schema cũ (label, confidence, ymin, xmin,
    ymax, xmax) để asdict() ra JSON cùng thứ tự key với API cũ.

    Attributes:
        label (str): Nhãn từ <ref> (hoặc prompt fallback), tối đa 40 ký tự.
        confidence (float | None): Output text không có confidence — luôn None.
        ymin (int): Toạ độ chuẩn hoá 0..1000.
        xmin (int): Toạ độ chuẩn hoá 0..1000.
        ymax (int): Toạ độ chuẩn hoá 0..1000.
        xmax (int): Toạ độ chuẩn hoá 0..1000.
    """

    label: str
    confidence: float | None
    ymin: int
    xmin: int
    ymax: int
    xmax: int
```

- [ ] **Step 3: Tạo parser (port nguyên văn `_parse` từ app.py, bỏ print)**

Tạo `src/features/locate/domain/services/ref_box_parser.py`:

```python
"""Parser thuần: ghép mỗi <box> với <ref> đứng TRƯỚC gần nhất trong output VLM.

Hỗ trợ cả hai dạng output:
  - <ref>label</ref><box>...</box><box>...</box>   (1 ref, nhiều box)
  - <ref>label1</ref><box>...</box><ref>label2</ref><box>...</box>
Không có <ref> nào -> dùng prompt làm nhãn fallback.

Lưu ý: thứ tự unpack 4 group của BOX_RE giữ nguyên theo code cũ
(group1->xmin, group2->ymin, group3->xmax, group4->ymax) — KHÔNG đổi,
hành vi này đang chạy đúng với frontend.
"""

import re

from src.features.locate.domain.entities.located_object import LocatedObject

REF_RE = re.compile(r"<ref>(.*?)</ref>")
BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def parse_ref_boxes(output: str, prompt: str) -> list[LocatedObject]:
    """Parse output text của VLM thành danh sách LocatedObject.

    Args:
        output (str): Text model sinh ra (chứa tag <ref>/<box>).
        prompt (str): Prompt gốc — dùng làm nhãn fallback khi thiếu <ref>.

    Returns:
        list[LocatedObject]: Rỗng nếu output không có <box> nào.
    """
    refs = [(m.end(), m.group(1).strip()) for m in REF_RE.finditer(output)]
    boxes = [
        (m.start(), int(m.group(1)), int(m.group(2)),
         int(m.group(3)), int(m.group(4)))
        for m in BOX_RE.finditer(output)
    ]
    if not boxes:
        return []

    default_label = prompt[:40] if prompt else "object"
    results = []
    for box_pos, xmin, ymin, xmax, ymax in boxes:
        # <ref> gần nhất có tag đóng đứng trước <box> này
        label = default_label
        for ref_end, ref_label in reversed(refs):
            if ref_end <= box_pos:
                label = ref_label or default_label
                break
        results.append(LocatedObject(
            label=label[:40], confidence=None,
            xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
        ))
    return results
```

- [ ] **Step 4: Tạo interfaces + exceptions**

Tạo `src/features/locate/domain/interfaces/vlm_engine.py`:

```python
"""Interface chuẩn cho engine VLM sinh text từ ảnh + prompt."""

import abc

from PIL import Image


class IVlmEngine(abc.ABC):
    """Quy định chuẩn infer() cho mọi VLM backend (MLX, ONNX...)."""

    @abc.abstractmethod
    def infer(self, image: Image.Image, prompt: str) -> str:
        """Sinh text output (chứa tag <ref>/<box>) — blocking.

        Args:
            image (Image.Image): Ảnh RGB.
            prompt (str): Câu lệnh định vị.

        Returns:
            str: Raw text từ model.
        """
        ...
```

Tạo `src/features/locate/domain/interfaces/image_loader.py`:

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

Tạo `src/features/locate/domain/exceptions.py`:

```python
"""Typed domain exceptions của feature locate."""


class ImageLoadError(Exception):
    """Raise khi không tải hoặc giải mã được ảnh đầu vào."""
```

- [ ] **Step 5: Chạy test, xác nhận pass**

Run: `uv run pytest tests/features/locate -v`
Expected: 7 PASS

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat(1stage): locate domain layer — LocatedObject, ref_box_parser (first tests), interfaces"
```

---

### Task 4: Application layer — `LocateObjectsUseCase`

**Files:**
- Create: `src/features/locate/application/__init__.py`, `.../application/use_cases/__init__.py`
- Create: `src/features/locate/application/use_cases/locate_objects.py`
- Create: `tests/features/locate/application/__init__.py`, `tests/features/locate/application/test_locate_objects.py`

- [ ] **Step 1: Viết test fail**

```bash
mkdir -p tests/features/locate/application
touch tests/features/locate/application/__init__.py
```

Tạo `tests/features/locate/application/test_locate_objects.py`:

```python
from PIL import Image

from src.features.locate.application.use_cases.locate_objects import (
    LocateObjectsCommand,
    LocateObjectsUseCase,
)


class FakeEngine:
    """IVlmEngine giả: trả output cố định, ghi lại prompt nhận được."""

    def __init__(self, output: str):
        self.output = output
        self.prompts = []

    def infer(self, image, prompt):
        self.prompts.append(prompt)
        return self.output


def test_execute_parses_engine_output_and_keeps_raw():
    engine = FakeEngine("<ref>cat</ref><box><100><200><300><400></box>")
    use_case = LocateObjectsUseCase(vlm_engine=engine)
    command = LocateObjectsCommand(
        image=Image.new("RGB", (10, 10)), prompt="find: cat"
    )

    result = use_case.execute(command)

    assert engine.prompts == ["find: cat"]
    assert result.raw_output == "<ref>cat</ref><box><100><200><300><400></box>"
    assert [o.label for o in result.objects] == ["cat"]


def test_execute_with_no_boxes_returns_empty_objects_but_raw_output():
    use_case = LocateObjectsUseCase(vlm_engine=FakeEngine("I see nothing"))
    command = LocateObjectsCommand(image=Image.new("RGB", (10, 10)), prompt="p")

    result = use_case.execute(command)

    assert result.objects == []
    assert result.raw_output == "I see nothing"
```

Run: `uv run pytest tests/features/locate/application -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Tạo use case**

```bash
mkdir -p src/features/locate/application/use_cases
touch src/features/locate/application/__init__.py src/features/locate/application/use_cases/__init__.py
```

Tạo `src/features/locate/application/use_cases/locate_objects.py`:

```python
"""Use Case điều phối định vị vật thể: infer VLM -> parse <ref>/<box>."""

from dataclasses import dataclass, field

from PIL import Image

from src.core.logging import logger
from src.features.locate.domain.entities.located_object import LocatedObject
from src.features.locate.domain.interfaces.vlm_engine import IVlmEngine
from src.features.locate.domain.services.ref_box_parser import parse_ref_boxes


@dataclass
class LocateObjectsCommand:
    """Input cho use case định vị.

    Attributes:
        image (Image.Image): Ảnh RGB đầu vào.
        prompt (str): Câu lệnh định vị (vd "find: cat, dog").
    """

    image: Image.Image
    prompt: str


@dataclass
class LocateObjectsResult:
    """Kết quả use case — giữ raw_output vì API cũ trả về cho client debug.

    Attributes:
        raw_output (str): Text gốc model sinh ra.
        objects (list[LocatedObject]): Vật thể parse được (có thể rỗng).
    """

    raw_output: str
    objects: list[LocatedObject] = field(default_factory=list)


@dataclass
class LocateObjectsUseCase:
    """Thin orchestrator: gọi engine rồi parse, không chứa logic khác.

    Attributes:
        vlm_engine (IVlmEngine): Backend VLM (MLX) được inject.
    """

    vlm_engine: IVlmEngine

    def execute(self, command: LocateObjectsCommand) -> LocateObjectsResult:
        """Chạy định vị trên một ảnh (blocking — controller tự đưa vào executor).

        Args:
            command (LocateObjectsCommand): Ảnh + prompt.

        Returns:
            LocateObjectsResult: Raw output + danh sách vật thể.
        """
        logger.info(f"[LocateObjects] prompt={command.prompt[:60]!r}")
        output = self.vlm_engine.infer(command.image, command.prompt)
        logger.debug(f"[LocateObjects] raw output: {output!r}")
        return LocateObjectsResult(
            raw_output=output,
            objects=parse_ref_boxes(output, command.prompt),
        )
```

- [ ] **Step 3: Chạy test, xác nhận pass**

Run: `uv run pytest tests/features/locate/application -v`
Expected: 2 PASS

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "feat(1stage): LocateObjectsUseCase with mocked-engine tests"
```

---

### Task 5: Infrastructure + AI provider + weights vào `artifacts/`

**Files:**
- Create: `src/features/locate/infrastructure/__init__.py`, `src/features/locate/infrastructure/http_image_loader.py`
- Create: `src/features/locate/ai/__init__.py`, `src/features/locate/ai/providers/__init__.py`, `src/features/locate/ai/providers/mlx_vlm_engine.py`
- Move (mv thường — gitignored): `local_model/` → `artifacts/local_model/`
- Move: `download_fast.sh` → `scripts/download_fast.sh` (`git mv`, sửa đường dẫn)
- Modify: `.gitignore` (root)
- Create: `tests/features/locate/infrastructure/__init__.py`, `tests/features/locate/infrastructure/test_http_image_loader.py`

- [ ] **Step 1: Viết test fail cho image loader**

```bash
mkdir -p tests/features/locate/infrastructure
touch tests/features/locate/infrastructure/__init__.py
```

Tạo `tests/features/locate/infrastructure/test_http_image_loader.py`:

```python
import base64
import io

import pytest
from PIL import Image

from src.features.locate.domain.exceptions import ImageLoadError
from src.features.locate.infrastructure.http_image_loader import HttpImageLoader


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

Run: `uv run pytest tests/features/locate/infrastructure -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 2: Tạo HttpImageLoader**

```bash
mkdir -p src/features/locate/infrastructure
touch src/features/locate/infrastructure/__init__.py
```

Tạo `src/features/locate/infrastructure/http_image_loader.py`:

```python
"""Nạp ảnh từ URL (httpx) hoặc base64 — hiện thực IImageLoader."""

import base64
import io

import httpx
from PIL import Image

from src.features.locate.domain.exceptions import ImageLoadError
from src.features.locate.domain.interfaces.image_loader import IImageLoader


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
                async with httpx.AsyncClient(timeout=20.0) as client:
                    r = await client.get(image_url)
                    r.raise_for_status()
                raw = r.content
            else:
                raw = base64.b64decode(image_base64.split(",")[-1])
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            raise ImageLoadError(str(e)) from e
```

(Khác backend-2-stage một chi tiết: KHÔNG có `follow_redirects=True` — giữ đúng hành vi app.py cũ của service này.)

Run: `uv run pytest tests/features/locate/infrastructure -v`
Expected: 2 PASS

- [ ] **Step 3: Tạo MlxVlmEngine (port `_infer` + lifespan load từ app.py)**

```bash
mkdir -p src/features/locate/ai/providers
touch src/features/locate/ai/__init__.py src/features/locate/ai/providers/__init__.py
```

Tạo `src/features/locate/ai/providers/mlx_vlm_engine.py`:

```python
"""MLX VLM engine — TOÀN BỘ import mlx_vlm bị nhốt trong file này.

Đổi backend (vd ONNX) = viết provider mới implement IVlmEngine,
không file nào khác phải sửa.
"""

import os
import tempfile

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image

from src.core.config import settings
from src.core.logging import logger
from src.features.locate.domain.interfaces.vlm_engine import IVlmEngine


class MlxVlmEngine(IVlmEngine):
    """Nạp LocateAnything-3B (MLX) một lần lúc khởi tạo; infer() blocking."""

    def __init__(self, model_path: str | None = None):
        """Nạp model + processor + config từ thư mục weights.

        Args:
            model_path (str | None): Override đường dẫn (mặc định
                settings.MODEL_PATH = artifacts/local_model).
        """
        path = str(model_path or settings.MODEL_PATH)
        self.model, self.processor = load(path)
        self.config = load_config(path)
        logger.info(f"[MlxVlmEngine] Model loaded from {path}")

    def infer(self, image: Image.Image, prompt: str) -> str:
        """Sinh text từ ảnh + prompt.

        mlx_vlm generate() nhận list đường dẫn file (không nhận PIL Image)
        -> ghi ảnh ra file tạm rồi xoá sau khi xong.
        """
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(tmp, format="JPEG")
            tmp_path = tmp.name
        try:
            fmt = apply_chat_template(
                self.processor, self.config, prompt, num_images=1
            )
            result = generate(
                self.model, self.processor, fmt, [tmp_path],
                max_tokens=settings.MAX_TOKENS, temp=0.0,
            )
            return result.text if hasattr(result, "text") else result
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
```

- [ ] **Step 4: Di chuyển weights + sửa download_fast.sh + .gitignore**

```bash
mkdir -p artifacts scripts
mv local_model artifacts/local_model
git mv download_fast.sh scripts/download_fast.sh
```

Trong `scripts/download_fast.sh`, thay 4 chỗ `local_model` → `artifacts/local_model`:

```bash
mkdir -p artifacts/local_model
# ... 2 lệnh aria2c:
  -d artifacts/local_model \
# ... lệnh huggingface-cli:
  --local-dir artifacts/local_model \
```

(Script chạy từ root `backend-1-stage/`: `bash scripts/download_fast.sh` — đường dẫn `.venv/bin/huggingface-cli` tương đối theo cwd vẫn đúng.)

Trong `.gitignore` root repo, thay:

```
backend-1-stage/local_model/
```

bằng:

```
backend-1-stage/artifacts/
```

- [ ] **Step 5: Xác nhận import sạch + test**

```bash
uv run python -c "from src.features.locate.ai.providers import mlx_vlm_engine; print('ok')"
uv run pytest -q
```

Expected: `ok` (import không load model — load chỉ xảy ra khi khởi tạo class), tất cả test pass.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat(1stage): HttpImageLoader + MlxVlmEngine provider, weights -> artifacts/local_model"
```

---

### Task 6: Presentation layer + `src/main.py`, xoá `app.py`

**Files:**
- Create: `src/features/locate/presentation/__init__.py`, `.../presentation/controllers/__init__.py`, `.../presentation/presenters/__init__.py`
- Create: `src/features/locate/presentation/presenters/http_locate_presenter.py`
- Create: `src/features/locate/presentation/presenters/image_annotator.py`
- Create: `src/features/locate/presentation/controllers/http_locate_controller.py`
- Create: `src/features/locate/presentation/di_container.py`
- Create: `src/main.py`
- Delete: `app.py`
- Move: `test_mlx.py` → `scripts/check_mlx.py` (sửa MODEL_PATH)
- Modify: `README.md` (root)
- Create: `tests/features/locate/presentation/__init__.py`, `tests/features/locate/presentation/test_http_locate_controller.py`

- [ ] **Step 1: Viết test fail cho controller (DI override, không load model 7GB)**

```bash
mkdir -p tests/features/locate/presentation
touch tests/features/locate/presentation/__init__.py
```

Tạo `tests/features/locate/presentation/test_http_locate_controller.py`:

```python
import base64
import io

from dependency_injector import providers
from fastapi.testclient import TestClient
from PIL import Image


class FakeEngine:
    """Thay MlxVlmEngine — không load model 7GB trong test."""

    def infer(self, image, prompt):
        return "<ref>cat</ref><box><100><200><300><400></box>"


def make_client() -> TestClient:
    from src.main import app, container

    container.vlm_engine.override(providers.Singleton(FakeEngine))
    return TestClient(app)


def _b64_image() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "blue").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_locate_returns_legacy_contract():
    client = make_client()
    with client:
        resp = client.post(
            "/api/locate",
            json={"prompt": "find: cat", "image_base64": _b64_image()},
        )
    body = resp.json()
    assert resp.status_code == 200
    assert body["success"] is True
    assert body["raw_output"] == "<ref>cat</ref><box><100><200><300><400></box>"
    assert body["objects"] == [{
        "label": "cat", "confidence": None,
        "ymin": 200, "xmin": 100, "ymax": 300, "xmax": 400,
    }]
    assert body["result_image_base64"].startswith("data:image/jpeg;base64,")


def test_locate_without_boxes_returns_success_false():
    client = make_client()
    with client:
        from src.main import container
        container.vlm_engine.override(
            providers.Singleton(type("E", (), {"infer": lambda s, i, p: "nothing"}))
        )
        resp = client.post(
            "/api/locate",
            json={"prompt": "find: cat", "image_base64": _b64_image()},
        )
    body = resp.json()
    assert body["success"] is False
    assert body["raw_output"] == "nothing"
    assert body["error"] == "No detections found"


def test_locate_requires_an_image_source():
    client = make_client()
    with client:
        resp = client.post("/api/locate", json={"prompt": "find: cat"})
    assert resp.status_code == 400
```

Run: `uv run pytest tests/features/locate/presentation -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.main'`

- [ ] **Step 2: Tạo presenter**

```bash
mkdir -p src/features/locate/presentation/controllers src/features/locate/presentation/presenters
touch src/features/locate/presentation/__init__.py \
      src/features/locate/presentation/controllers/__init__.py \
      src/features/locate/presentation/presenters/__init__.py
```

Tạo `src/features/locate/presentation/presenters/http_locate_presenter.py`:

```python
"""Pydantic schema + chuyển đổi entity -> JSON cho API locate."""

from dataclasses import asdict
from typing import Optional

from pydantic import BaseModel

from src.features.locate.domain.entities.located_object import LocatedObject


class LocateRequest(BaseModel):
    """Body của POST /api/locate — contract cũ giữ nguyên.

    Attributes:
        prompt (str): Câu lệnh định vị.
        image_url (str | None): URL ảnh.
        image_base64 (str | None): Ảnh base64.
    """

    prompt: str
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


def present_objects(objects: list[LocatedObject]) -> list[dict]:
    """LocatedObject -> dict, key cùng thứ tự model_dump() của schema cũ."""
    return [asdict(o) for o in objects]
```

- [ ] **Step 3: Tạo image_annotator (move `_annotate` từ app.py nguyên văn)**

Tạo `src/features/locate/presentation/presenters/image_annotator.py` — copy `COLORS_BGR` (app.py:34-40) và thân `_annotate` (app.py:113-166) nguyên văn, đổi chữ ký nhận `LocatedObject`:

```python
"""Vẽ bounding box + nhãn lên ảnh (toạ độ /1000 -> pixel), xuất JPEG base64."""

import base64

import cv2
import numpy as np
from PIL import Image

from src.features.locate.domain.entities.located_object import LocatedObject

COLORS_BGR = [
    (0, 200, 0),
    (60, 90, 230),
    (0, 180, 200),
    (0, 140, 255),
    (160, 60, 200),
]


def annotate(image: Image.Image, objects: list[LocatedObject]) -> str:
    """Vẽ box + nhãn bằng OpenCV, trả data-URL JPEG base64."""
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = max(0.6, min(w, h) / 700)
    txt_thick = max(1, round(fscale))
    box_thick = txt_thick + 1

    for i, obj in enumerate(objects):
        color = COLORS_BGR[i % len(COLORS_BGR)]

        x1 = int(obj.xmin * w / 1000)
        y1 = int(obj.ymin * h / 1000)
        x2 = int(obj.xmax * w / 1000)
        y2 = int(obj.ymax * h / 1000)

        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick)

        label = obj.label[:40] or "object"
        if obj.confidence is not None:
            label += f"  {obj.confidence * 100:.0f}%"

        (tw, th), baseline = cv2.getTextSize(label, font, fscale, txt_thick)
        pad = 4
        full_h = th + baseline

        # Nhãn đặt TRÊN box khi còn chỗ, ngược lại đặt TRONG mép trên
        if y1 > full_h + pad * 2:
            bg_y1 = y1 - full_h - pad * 2
            bg_y2 = y1
            txt_y = y1 - baseline - pad
        else:
            bg_y1 = y1
            bg_y2 = min(y1 + full_h + pad * 2, h - 1)
            txt_y = min(y1 + th + pad, h - 1)

        bg_x2 = min(x1 + tw + pad * 2, w - 1)

        cv2.rectangle(img, (x1, bg_y1), (bg_x2, bg_y2), color, cv2.FILLED)
        cv2.putText(img, label, (x1 + pad, txt_y),
                    font, fscale, (0, 0, 0), txt_thick + 2, cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad, txt_y),
                    font, fscale, (255, 255, 255), txt_thick, cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
```

- [ ] **Step 4: Tạo DI container + controller**

Tạo `src/features/locate/presentation/di_container.py`:

```python
"""Dependency Injection container cho feature locate."""

from dependency_injector import containers, providers

from src.features.locate.ai.providers.mlx_vlm_engine import MlxVlmEngine
from src.features.locate.application.use_cases.locate_objects import (
    LocateObjectsUseCase,
)
from src.features.locate.infrastructure.http_image_loader import HttpImageLoader


class LocateContainer(containers.DeclarativeContainer):
    """Model 7GB = Singleton (nạp 1 lần), use case = Factory."""

    vlm_engine = providers.Singleton(MlxVlmEngine)
    image_loader = providers.Singleton(HttpImageLoader)
    locate_use_case = providers.Factory(
        LocateObjectsUseCase, vlm_engine=vlm_engine
    )
```

Tạo `src/features/locate/presentation/controllers/http_locate_controller.py`:

```python
"""Router FastAPI cho locate API — contract cũ giữ nguyên."""

import asyncio
from functools import partial

from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends, HTTPException

from src.features.locate.application.use_cases.locate_objects import (
    LocateObjectsCommand,
    LocateObjectsUseCase,
)
from src.features.locate.domain.exceptions import ImageLoadError
from src.features.locate.domain.interfaces.image_loader import IImageLoader
from src.features.locate.presentation.di_container import LocateContainer
from src.features.locate.presentation.presenters.http_locate_presenter import (
    LocateRequest,
    present_objects,
)
from src.features.locate.presentation.presenters.image_annotator import annotate

router = APIRouter()


@router.post("/api/locate")
@inject
async def locate(
    request: LocateRequest,
    use_case: LocateObjectsUseCase = Depends(
        Provide[LocateContainer.locate_use_case]
    ),
    image_loader: IImageLoader = Depends(Provide[LocateContainer.image_loader]),
):
    """Parse request -> load ảnh -> use case -> JSON + ảnh annotate."""
    if not request.image_url and not request.image_base64:
        raise HTTPException(
            status_code=400, detail="Provide image_url or image_base64"
        )
    try:
        image = await image_loader.load(request.image_url, request.image_base64)
    except ImageLoadError as e:
        # cải tiến nhỏ so với app.py cũ (trả 500): ảnh hỏng là lỗi client -> 400
        raise HTTPException(status_code=400, detail=f"Cannot load image: {e}")

    try:
        command = LocateObjectsCommand(image=image, prompt=request.prompt)
        result = await asyncio.get_event_loop().run_in_executor(
            None, partial(use_case.execute, command)
        )
        if not result.objects:
            return {
                "success": False,
                "raw_output": result.raw_output,
                "error": "No detections found",
            }
        return {
            "success": True,
            "raw_output": result.raw_output,
            "objects": present_objects(result.objects),
            "result_image_base64": annotate(image, result.objects),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 5: Tạo src/main.py + xoá app.py + chuyển smoke script**

Tạo `src/main.py`:

```python
"""Khởi tạo FastAPI app: wire DI container, nạp model MLX lúc startup."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.logging import logger
from src.features.locate.presentation.controllers import http_locate_controller
from src.features.locate.presentation.di_container import LocateContainer

container = LocateContainer()
container.wire(modules=[http_locate_controller])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp trước MLX engine (Singleton) để request đầu không chờ 7GB."""
    container.vlm_engine()
    logger.info("Model loaded.")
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
app.include_router(http_locate_controller.router)
```

```bash
git rm app.py
git mv test_mlx.py scripts/check_mlx.py
```

Trong `scripts/check_mlx.py` sửa dòng:

```python
MODEL_PATH = "./local_model"
```

thành:

```python
MODEL_PATH = "./artifacts/local_model"
```

- [ ] **Step 6: Chạy test controller + toàn bộ test**

Run: `uv run pytest tests/features/locate/presentation -v`
Expected: 3 PASS

Run: `uv run pytest -q`
Expected: tất cả pass

- [ ] **Step 7: Cập nhật README.md (root)**

Bước 1 (tải weights): `bash download_fast.sh` → `bash scripts/download_fast.sh`, ghi chú script tải vào `artifacts/local_model/`.

Bước 2 (chạy backend), thay khối lệnh:

```bash
cd backend-1-stage
source .venv/bin/activate
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

(hoặc `uv run uvicorn src.main:app --host 0.0.0.0 --port 8000`.)

Section Cấu trúc thư mục, mô tả mới:

```markdown
- `/backend-1-stage`: Service MLX LocateAnything-3B theo AI Clean Architecture:
  - `src/core/` — config + logging
  - `src/features/locate/` — domain / application / infrastructure / presentation / ai
  - `artifacts/local_model/` — model weights (~7GB, gitignored)
  - `scripts/` — download_fast.sh, check_mlx.py
```

- [ ] **Step 8: Smoke test server thật (tuỳ chọn, cần ~8GB RAM)**

```bash
uv run uvicorn src.main:app --port 8000 &
sleep 90 && curl -s -X POST localhost:8000/api/locate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "find: cat", "image_url": "http://images.cocodataset.org/val2017/000000039769.jpg"}' | head -c 300
kill %1
```

Expected: JSON `{"success": true, "raw_output": "<ref>...", ...}`

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "feat(1stage): presentation layer + DI + src/main.py, remove app.py"
```

---

## Tiêu chí hoàn thành

1. `uv run pytest -q` trong `backend-1-stage/` pass toàn bộ (parser 7 test, use case 2, loader 2, controller 3, config 3).
2. `POST /api/locate` trả JSON cùng key/giá trị như trước (test contract Task 6; khác biệt duy nhất có chủ đích: ảnh hỏng trả 400 thay vì 500).
3. Frontend không cần sửa dòng nào (vẫn gọi port 8001/8000 như đang cấu hình).
4. Không file nào ngoài `src/features/locate/ai/providers/` import `mlx_vlm` (kiểm: `grep -rn "mlx_vlm" src/ --include="*.py" | grep -v "ai/providers"` — phải rỗng).
5. Không còn file .py ở root `backend-1-stage/` ngoài `conftest.py`.
