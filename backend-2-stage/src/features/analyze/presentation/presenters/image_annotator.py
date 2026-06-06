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
