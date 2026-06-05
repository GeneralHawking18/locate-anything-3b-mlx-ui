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
