"""
FastAPI inference server for mlx-community/LocateAnything-3B-8bit.

Model output format (when <ref> present):
  <ref>label</ref><box><ymin><xmin><ymax><xmax></box>

Fallback when no <ref>: bare <box> tags are parsed and the prompt is
used as the label. Confidence is NOT available in the text output.
"""

import io, base64, re, asyncio
from functools import partial
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_PATH = "./local_model"
model = processor = config = None

REF_RE = re.compile(r"<ref>(.*?)</ref>")
BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")

COLORS_BGR = [
    (0, 200, 0),
    (60, 90, 230),
    (0, 180, 200),
    (0, 140, 255),
    (160, 60, 200),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, config
    model, processor = load(MODEL_PATH)
    config = load_config(MODEL_PATH)
    print("Model loaded.")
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
    prompt: str
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


class DetectedObject(BaseModel):
    label: str
    confidence: Optional[float] = None
    ymin: int
    xmin: int
    ymax: int
    xmax: int


def _parse(output: str, prompt: str) -> list[DetectedObject]:
    """
    Associate each <box> with the nearest <ref> that appears BEFORE it.
    Handles both:
      - <ref>label</ref><box>...</box><box>...</box>  (one ref, many boxes)
      - <ref>label1</ref><box>...</box><ref>label2</ref><box>...</box>
    Falls back to the prompt when no <ref> exists in the output.
    """
    print(f"[parse] raw output: {output!r}")

    # Collect all <ref> tags with their end-position in the string
    refs = [(m.end(), m.group(1).strip()) for m in REF_RE.finditer(output)]
    # Collect all <box> tags with their start-position
    boxes = [(m.start(), int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
             for m in BOX_RE.finditer(output)]

    if not boxes:
        return []

    default_label = prompt[:40] if prompt else "object"
    results = []
    for box_pos, xmin, ymin, xmax, ymax in boxes:
        # Most recent <ref> whose closing tag appears before this <box>
        label = default_label
        for ref_end, ref_label in reversed(refs):
            if ref_end <= box_pos:
                label = ref_label or default_label
                break
        results.append(DetectedObject(
            label=label[:40], confidence=None,
            xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
        ))

    return results


def _annotate(image: Image.Image, objects: list[DetectedObject]) -> str:
    """Draw bounding boxes + labels with OpenCV."""
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    fscale     = max(0.6, min(w, h) / 700)
    txt_thick  = max(1, round(fscale))
    box_thick  = txt_thick + 1

    for i, obj in enumerate(objects):
        color = COLORS_BGR[i % len(COLORS_BGR)]

        x1 = int(obj.xmin * w / 1000)
        y1 = int(obj.ymin * h / 1000)
        x2 = int(obj.xmax * w / 1000)
        y2 = int(obj.ymax * h / 1000)

        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick)

        label = obj.label[:40] or "object"
        if obj.confidence is not None:
            label += f"  {obj.confidence * 100:.0f}%"

        # baseline = descent below text baseline; needed for correct bg height
        (tw, th), baseline = cv2.getTextSize(label, font, fscale, txt_thick)
        pad = 4
        full_h = th + baseline  # total glyph height

        # Draw label ABOVE the box when there's room, else INSIDE at the top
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
        # outline in black first, then white fill — always visible regardless of bg
        cv2.putText(img, label, (x1 + pad, txt_y),
                    font, fscale, (0, 0, 0), txt_thick + 2, cv2.LINE_AA)
        cv2.putText(img, label, (x1 + pad, txt_y),
                    font, fscale, (255, 255, 255), txt_thick, cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


import tempfile
import os

def _infer(pil_image: Image.Image, prompt: str) -> str:
    # mlx_vlm generate() expects a list of file paths (strings), not PIL Images.
    # So we save the image to a temporary file first.
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        # Convert RGBA to RGB if needed before saving as JPEG
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        pil_image.save(tmp, format="JPEG")
        tmp_path = tmp.name

    try:
        fmt = apply_chat_template(processor, config, prompt, num_images=1)
        result = generate(model, processor, fmt, [tmp_path], max_tokens=512, temp=0.0)
        return result.text if hasattr(result, "text") else result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/locate")
async def locate(req: Req):
    if not req.image_url and not req.image_base64:
        raise HTTPException(status_code=400, detail="Provide image_url or image_base64")

    try:
        if req.image_url:
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.get(req.image_url)
                r.raise_for_status()
                image = Image.open(io.BytesIO(r.content)).convert("RGB")
        else:
            b64 = req.image_base64.split(",")[-1]
            image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

        output = await asyncio.get_event_loop().run_in_executor(
            None, partial(_infer, image, req.prompt)
        )

        objects = _parse(output, req.prompt)
        if not objects:
            return {"success": False, "raw_output": output, "error": "No detections found"}

        result_image = _annotate(image, objects)
        return {
            "success": True,
            "raw_output": output,
            "objects": [o.model_dump() for o in objects],
            "result_image_base64": result_image,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
