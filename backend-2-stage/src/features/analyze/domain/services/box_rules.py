"""Pure-logic helpers for bbox padding, clamping, size filtering, and dedup."""

from src.features.analyze.domain.entities.detection import Detection

PAD_RATIO = 0.10
MIN_SIDE = 16
MAX_AREA_RATIO = 0.90
# Cùng một vật bị bắt ra các box lệch nhau (IoU thường chỉ 0.45-0.6)
# — 0.45 gộp được chúng mà 2 vật đứng cạnh nhau hiếm khi chạm
NMS_IOU = 0.45
# Box nằm gọn >=80% trong box to score cao hơn gần như chắc chắn là mảnh vụn
# của cùng một vật (sliver lưng/đầu ở conf thấp). Đánh đổi: vật lồng thật
# (cà vạt trên người) cũng bị đè — chấp nhận, stage-2 crop theo box chính.
IOMIN_THR = 0.8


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


def covers_most_of_image(
    x1: int, y1: int, x2: int, y2: int,
    img_w: int, img_h: int, max_ratio: float = MAX_AREA_RATIO,
) -> bool:
    """True if the box covers more than max_ratio of the image area.

    YOLOE prompt-free sometimes emits scene-level boxes spanning the whole
    image (e.g. "courtyard", "snowstorm") — these are backgrounds, not objects.
    """
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    return box_area > img_w * img_h * max_ratio


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = ((a.x2 - a.x1) * (a.y2 - a.y1)
             + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)
    return inter / union if union > 0 else 0.0


def class_agnostic_nms(dets: list[Detection], iou_thr: float = NMS_IOU) -> list[Detection]:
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


def iomin_suppress(dets: list[Detection], thr: float = IOMIN_THR) -> list[Detection]:
    """Bỏ box nằm gọn (>= thr) trong box score cao hơn — khử sliver mà NMS lọt."""
    kept: list[Detection] = []
    for det in sorted(dets, key=lambda d: -d.confidence):
        if all(_iomin(det, k) < thr for k in kept):
            kept.append(det)
    return kept


def dedupe_boxes(dets: list[Detection]) -> list[Detection]:
    """Khử box trùng trên cùng một vật: NMS class-agnostic rồi đè sliver lồng nhau."""
    return iomin_suppress(class_agnostic_nms(dets, NMS_IOU), IOMIN_THR)
