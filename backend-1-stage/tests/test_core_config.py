from src.core.config import PROJECT_ROOT, settings


def test_project_root_is_backend_1_stage():
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert PROJECT_ROOT.name == "backend-1-stage"


def test_model_path_points_to_artifacts():
    assert settings.MODEL_PATH == PROJECT_ROOT / "artifacts" / "local_model"


def test_generation_defaults_match_legacy_app():
    assert settings.MAX_TOKENS == 512
