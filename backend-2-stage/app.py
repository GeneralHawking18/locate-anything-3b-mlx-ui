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
from typing import Literal, Optional

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)
from src.features.analyze.ai.models.zero_shot_classifier import CocaClassifier
from src.features.analyze.ai.models.yoloe_detector import YoloeDetector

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
    classifier = CocaClassifier(label_sets=("imagenet", "lvis"))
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
    labels: Literal["imagenet", "lvis"] = "imagenet"


def _run_pipeline(image: Image.Image, conf: float, top_k: int, labels: str) -> list[dict]:
    detections = detector.detect(image, conf=conf)
    img_w, img_h = image.size

    kept, crops = [], []
    for det in detections:
        if covers_most_of_image(det.x1, det.y1, det.x2, det.y2, img_w, img_h):
            continue
        x1, y1, x2, y2 = expand_and_clamp(det.x1, det.y1, det.x2, det.y2, img_w, img_h)
        if is_too_small(x1, y1, x2, y2):
            continue
        kept.append(det)
        crops.append(image.crop((x1, y1, x2, y2)))

    labels_per_crop = classifier.classify(crops, top_k=top_k, label_set=labels)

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
    """Draw boxes; label = ImageNet top-1 + score."""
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
            None, partial(_run_pipeline, image, req.conf, req.top_k, req.labels)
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
