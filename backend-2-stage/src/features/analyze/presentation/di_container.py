"""Dependency Injection container cho feature analyze."""

from dependency_injector import containers, providers

from src.features.analyze.ai.models.yoloe_detector import YoloeDetector
from src.features.analyze.ai.models.zero_shot_classifier import ZeroShotClassifier
from src.features.analyze.application.use_cases.analyze_image import (
    AnalyzeImageUseCase,
)
from src.features.analyze.infrastructure.http_image_loader import HttpImageLoader


class AnalyzeContainer(containers.DeclarativeContainer):
    """Vòng đời thành phần: model nặng = Singleton, use case = Factory."""

    detector = providers.Singleton(YoloeDetector)
    classifier = providers.Singleton(
        ZeroShotClassifier, label_sets=("imagenet", "lvis")
    )
    image_loader = providers.Singleton(HttpImageLoader)
    analyze_use_case = providers.Factory(
        AnalyzeImageUseCase, detector=detector, classifier=classifier
    )
