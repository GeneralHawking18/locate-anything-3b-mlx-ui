"""Cấu hình tập trung cho service backend-1-stage (MLX LocateAnything-3B)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/core/config.py -> src/core -> src -> backend-1-stage/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Biến cấu hình service, override được qua .env hoặc env var.

    Attributes:
        LOG_LEVEL (str): Mức log loguru.
        MODEL_PATH (Path): Thư mục weights MLX (mặc định artifacts/local_model).
        MAX_TOKENS (int): Giới hạn token sinh ra mỗi lần infer.
    """

    LOG_LEVEL: str = "INFO"
    MODEL_PATH: Path = PROJECT_ROOT / "artifacts" / "local_model"
    MAX_TOKENS: int = 512

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = AppSettings()  # Singleton — mọi module import trực tiếp
