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
