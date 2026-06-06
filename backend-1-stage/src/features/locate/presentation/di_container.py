"""Dependency Injection container cho feature locate."""

from dependency_injector import containers, providers

from src.features.locate.ai.providers.mlx_vlm_engine import MlxVlmEngine
from src.features.locate.application.use_cases.locate_objects import (
    LocateObjectsUseCase,
)
from src.features.locate.infrastructure.http_image_loader import HttpImageLoader


class LocateContainer(containers.DeclarativeContainer):
    """Model 7GB = Singleton (nạp 1 lần), use case = Factory."""

    vlm_engine = providers.Singleton(MlxVlmEngine)
    image_loader = providers.Singleton(HttpImageLoader)
    locate_use_case = providers.Factory(
        LocateObjectsUseCase, vlm_engine=vlm_engine
    )
