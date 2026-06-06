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
