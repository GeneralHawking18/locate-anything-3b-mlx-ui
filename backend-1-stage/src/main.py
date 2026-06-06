"""Khởi tạo FastAPI app: wire DI container, nạp model MLX lúc startup."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.logging import logger
from src.features.locate.presentation.controllers import http_locate_controller
from src.features.locate.presentation.di_container import LocateContainer

container = LocateContainer()
container.wire(modules=[http_locate_controller])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp trước MLX engine (Singleton) để request đầu không chờ 7GB."""
    container.vlm_engine()
    logger.info("Model loaded.")
    yield


app = FastAPI(lifespan=lifespan)
app.container = container
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(http_locate_controller.router)
