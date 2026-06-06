"""Khởi tạo FastAPI app: wire DI container, nạp model lúc startup."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.logging import logger
from src.features.analyze.presentation.controllers import http_analyze_controller
from src.features.analyze.presentation.di_container import AnalyzeContainer

container = AnalyzeContainer()
container.wire(modules=[http_analyze_controller])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp trước detector + classifier (Singleton) để request đầu không chờ."""
    detector = container.detector()
    container.classifier()
    logger.info(f"Models loaded (device={detector.device}).")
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
app.include_router(http_analyze_controller.router)
