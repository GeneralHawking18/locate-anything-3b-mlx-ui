"""Pure-logic helpers for bbox padding, clamping, and size filtering."""

PAD_RATIO = 0.10
MIN_SIDE = 16
MAX_AREA_RATIO = 0.90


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
