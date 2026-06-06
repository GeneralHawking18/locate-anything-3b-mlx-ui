from src.features.benchmark.infrastructure.coco_categories import (
    CATEGORY_ID_TO_INDEX,
    CATEGORY_IDS,
    NAME_TO_CATEGORY_ID,
    NAMES,
)


def test_exactly_80_classes():
    assert len(NAMES) == 80
    assert len(CATEGORY_IDS) == 80
    assert len(set(NAMES)) == 80  # không trùng tên


def test_category_ids_ascending_with_official_gaps():
    assert CATEGORY_IDS == sorted(CATEGORY_IDS)
    assert CATEGORY_IDS[0] == 1 and CATEGORY_IDS[-1] == 90
    # các id bị COCO bỏ trống không được xuất hiện
    for missing in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83):
        assert missing not in CATEGORY_IDS


def test_known_name_to_category_id_mappings():
    assert NAME_TO_CATEGORY_ID["person"] == 1
    assert NAME_TO_CATEGORY_ID["stop sign"] == 13   # sau gap 12
    assert NAME_TO_CATEGORY_ID["bottle"] == 44
    assert NAME_TO_CATEGORY_ID["dining table"] == 67
    assert NAME_TO_CATEGORY_ID["toothbrush"] == 90


def test_category_id_to_index_roundtrip():
    assert CATEGORY_ID_TO_INDEX[1] == 0
    assert CATEGORY_ID_TO_INDEX[90] == 79
    for idx, cid in enumerate(CATEGORY_IDS):
        assert CATEGORY_ID_TO_INDEX[cid] == idx
