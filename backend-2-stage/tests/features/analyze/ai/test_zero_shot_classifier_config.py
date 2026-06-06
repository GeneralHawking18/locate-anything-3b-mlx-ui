import pytest

from src.features.analyze.ai.models.zero_shot_classifier import (
    MODELS,
    cache_path,
    load_classnames,
    resolve_pretrained,
)


def test_legacy_coca_caches_keep_old_filenames():
    assert cache_path("coca", "imagenet").name == "imagenet_text_embeddings.pt"
    assert cache_path("coca", "lvis").name == "lvis_text_embeddings.pt"


def test_new_caches_are_namespaced_by_model_and_label_set():
    assert cache_path("coca", "coco").name == "text_embeddings_coca_coco.pt"
    assert cache_path("siglip", "coco").name == "text_embeddings_siglip_coco.pt"
    assert cache_path("siglip", "imagenet").name == "text_embeddings_siglip_imagenet.pt"


def test_model_registry_has_coca_and_siglip():
    assert MODELS["coca"] == ("coca_ViT-L-14", "laion2b_s13b_b90k")
    assert MODELS["siglip"] == ("ViT-SO400M-14-SigLIP-384", "webli")


def test_coco_label_set_loads_80_names_in_order():
    names = load_classnames("coco")
    assert len(names) == 80
    assert names[0] == "person"
    assert names[-1] == "toothbrush"


def test_unknown_label_set_raises():
    with pytest.raises(ValueError):
        load_classnames("openimages")


def test_resolve_pretrained_falls_back_to_hub_tag():
    # khi chưa tải weights local, phải trả về tag của open_clip
    result = resolve_pretrained("coca")
    assert result == "laion2b_s13b_b90k"
