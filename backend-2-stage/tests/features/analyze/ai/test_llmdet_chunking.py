from src.features.analyze.ai.models.llmdet_detector import (
    class_agnostic_nms,
    iomin_suppress,
    pack_classes,
)
from src.features.analyze.domain.entities.detection import Detection


def word_count(name: str) -> int:
    """Fake tokenizer: 1 token mỗi từ (logic đóng gói không phụ thuộc tokenizer thật)."""
    return len(name.split())


def test_pack_classes_respects_budget_and_order():
    names = ["cat", "polar bear", "dog", "fire hydrant", "ant"]
    chunks = pack_classes(names, word_count, budget=3)
    # tham lam theo thứ tự: [cat(1)+polar bear(2)=3], [dog(1)+fire hydrant(2)=3], [ant(1)]
    assert chunks == [["cat", "polar bear"], ["dog", "fire hydrant"], ["ant"]]


def test_pack_classes_loses_nothing_and_keeps_order():
    names = [f"class {i}" for i in range(100)]  # mỗi tên 2 token
    chunks = pack_classes(names, word_count, budget=7)  # 3 tên/chunk
    flat = [n for c in chunks for n in c]
    assert flat == names                       # không sót, không trùng, đúng thứ tự
    assert all(sum(word_count(n) for n in c) <= 7 for c in chunks)


def test_pack_classes_single_name_over_budget_gets_own_chunk():
    # tên dài hơn budget vẫn phải được giữ (một mình một chunk) thay vì bị bỏ
    chunks = pack_classes(["a b c d", "e"], word_count, budget=2)
    assert chunks == [["a b c d"], ["e"]]


def _det(conf, x1, y1, x2, y2, label="x"):
    return Detection(label, conf, x1, y1, x2, y2)


def test_nms_merges_near_duplicates_keeps_highest_score():
    a = _det(0.9, 0, 0, 100, 100, "fox")
    b = _det(0.7, 2, 2, 100, 100, "cub")     # IoU ~0.96 với a -> bị đè
    kept = class_agnostic_nms([b, a], iou_thr=0.7)
    assert kept == [a]


def test_nms_keeps_separate_and_nested_boxes():
    big = _det(0.9, 0, 0, 200, 200, "person")
    nested = _det(0.8, 80, 80, 120, 130, "tie")   # lồng trong big, IoU = 2000/40000 = 0.05
    far = _det(0.7, 300, 300, 400, 400, "dog")    # không chạm
    kept = class_agnostic_nms([big, nested, far], iou_thr=0.7)
    assert kept == [big, nested, far]


def test_nms_empty_input():
    assert class_agnostic_nms([], iou_thr=0.7) == []


def test_iomin_drops_sliver_nested_in_higher_score_box():
    big = _det(0.9, 0, 0, 200, 200, "dog")
    sliver = _det(0.5, 10, 20, 190, 40, "wolf")  # mảnh mỏng nằm gọn trong big
    # IoU sliver/big chỉ ~0.09 nên NMS thường không đè — IoMin phải đè
    assert iomin_suppress([sliver, big], thr=0.8) == [big]


def test_iomin_keeps_partial_overlap():
    a = _det(0.9, 0, 0, 100, 100, "cat")
    b = _det(0.8, 50, 0, 150, 100, "dog")  # giao 50% box nhỏ -> dưới ngưỡng 0.8
    assert iomin_suppress([a, b], thr=0.8) == [a, b]


def test_iomin_empty_input():
    assert iomin_suppress([], thr=0.8) == []
