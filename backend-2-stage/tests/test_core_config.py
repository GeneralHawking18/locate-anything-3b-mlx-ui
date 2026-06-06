from src.core.config import PROJECT_ROOT, settings


def test_project_root_is_backend_2_stage():
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert PROJECT_ROOT.name == "backend-2-stage"


def test_artifact_dirs_derive_from_artifacts_dir():
    assert settings.weights_dir == settings.ARTIFACTS_DIR / "weights"
    assert settings.embeddings_dir == settings.ARTIFACTS_DIR / "embeddings"
    assert settings.labels_dir == settings.ARTIFACTS_DIR / "labels"


def test_pipeline_defaults_match_legacy_app():
    assert settings.DEFAULT_CONF == 0.25
    assert settings.DEFAULT_TOP_K == 3
