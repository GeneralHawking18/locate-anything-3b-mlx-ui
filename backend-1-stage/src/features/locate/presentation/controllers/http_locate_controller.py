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
