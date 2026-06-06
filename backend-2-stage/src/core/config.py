"""Cấu hình tập trung cho service backend-2-stage.

Mọi đường dẫn artifacts (weights, embeddings, labels) và tham số mặc định
của pipeline đọc từ đây — không module nào tự hardcode đường dẫn.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/core/config.py -> src/core -> src -> backend-2-stage/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Biến cấu hình service, override được qua .env hoặc env var.

    Attributes:
        LOG_LEVEL (str): Mức log của loguru (INFO, DEBUG...).
        ARTIFACTS_DIR (Path): Thư mục chứa weights/embeddings/labels.
        BENCHMARK_DIR (Path): Thư mục data + results của benchmark.
        DEFAULT_CONF (float): Ngưỡng confidence mặc định của detector.
        DEFAULT_TOP_K (int): Số nhãn mặc định classifier trả về mỗi vật thể.
    """

    LOG_LEVEL: str = "INFO"
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    BENCHMARK_DIR: Path = PROJECT_ROOT / "benchmark"
    DEFAULT_CONF: float = 0.25
    DEFAULT_TOP_K: int = 3

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def weights_dir(self) -> Path:
        """Thư mục model weights (.pt, .safetensors) — gitignored."""
        return self.ARTIFACTS_DIR / "weights"

    @property
    def embeddings_dir(self) -> Path:
        """Thư mục cache text embeddings (.pt) — gitignored."""
        return self.ARTIFACTS_DIR / "embeddings"

    @property
    def labels_dir(self) -> Path:
        """Thư mục label files (.txt) — track trong git."""
        return self.ARTIFACTS_DIR / "labels"


settings = AppSettings()  # Singleton — mọi module import trực tiếp
