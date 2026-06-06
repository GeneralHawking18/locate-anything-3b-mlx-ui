"""LLMDet-Large adapter — cùng interface detect() với YoloeDetector/RfDetrDetector.

Open-vocabulary: prompt = 1203 tên class LVIS. Họ Grounding-DINO giới hạn
max_text_len=256 token nên vocab chia thành nhiều chunk, forward từng chunk
rồi gộp bằng NMS class-agnostic (score là sigmoid độc lập từng class nên
gộp xuyên chunk không làm méo ranking). Đây cũng là protocol các tác giả
dùng khi đo LVIS (chunked evaluation).
"""

from collections.abc import Callable

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.core.config import settings
from src.features.analyze.domain.entities.detection import Detection
from src.features.analyze.domain.interfaces.detector import IDetector
from src.shared.utils.device import pick_device

MODEL_ID = "iSEE-Laboratory/llmdet_large"
LVIS_FILE = settings.labels_dir / "lvis_classes.txt"
# 256 (max_text_len) trừ dự phòng special tokens / separator
TOKEN_BUDGET = 240
# Cùng một vật bị nhiều chunk bắt ra các box lệch nhau (IoU thường chỉ 0.45-0.6)
# — 0.7 để lọt gần hết; 0.45 gộp được chúng mà 2 vật đứng cạnh nhau hiếm khi chạm
NMS_IOU = 0.45
# Box nằm gọn >=80% trong box to score cao hơn gần như chắc chắn là mảnh vụn
# của cùng một vật (sliver lưng/đầu ở conf thấp). Đánh đổi: vật lồng thật
# (cà vạt trên người) cũng bị đè — chấp nhận, stage-2 crop theo box chính.
IOMIN_THR = 0.8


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


def _iomin(a: Detection, b: Detection) -> float:
    """Giao / diện tích box nhỏ hơn — bằng 1.0 khi box nhỏ nằm gọn trong box to."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    smaller = min((a.x2 - a.x1) * (a.y2 - a.y1),
                  (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / smaller if smaller > 0 else 0.0


def iomin_suppress(dets: list[Detection], thr: float) -> list[Detection]:
    """Bỏ box nằm gọn (>= thr) trong box score cao hơn — khử sliver mà NMS lọt."""
    kept: list[Detection] = []
    for det in sorted(dets, key=lambda d: -d.confidence):
        if all(_iomin(det, k) < thr for k in kept):
            kept.append(det)
    return kept


class LlmdetDetector(IDetector):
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
        return iomin_suppress(class_agnostic_nms(detections, NMS_IOU), IOMIN_THR)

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
