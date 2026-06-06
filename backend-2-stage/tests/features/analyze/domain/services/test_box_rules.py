from src.features.analyze.domain.services.box_rules import (
    covers_most_of_image,
    expand_and_clamp,
    is_too_small,
)


def test_expand_adds_10_percent_padding():
    # box 100x100 tại (100,100) trong ảnh 1000x1000 -> pad 10 px mỗi phía
    assert expand_and_clamp(100, 100, 200, 200, 1000, 1000) == (90, 90, 210, 210)


def test_expand_clamps_to_image_bounds():
    # box sát mép trái-trên: không được âm
    assert expand_and_clamp(0, 0, 100, 100, 1000, 1000) == (0, 0, 110, 110)
    # box sát mép phải-dưới: không vượt kích thước ảnh
    assert expand_and_clamp(900, 900, 1000, 1000, 1000, 1000) == (890, 890, 1000, 1000)


def test_is_too_small():
    assert is_too_small(0, 0, 15, 100) is True   # rộng 15 < 16
    assert is_too_small(0, 0, 100, 15) is True   # cao 15 < 16
    assert is_too_small(0, 0, 16, 16) is False   # đúng 16 thì OK


def test_covers_most_of_image():
    # box phủ toàn ảnh -> loại (box "cảnh nền" của YOLOE)
    assert covers_most_of_image(0, 0, 1000, 1000, 1000, 1000) is True
    # box phủ 95% diện tích -> loại
    assert covers_most_of_image(0, 0, 1000, 950, 1000, 1000) is True
    # box phủ 50% diện tích -> giữ
    assert covers_most_of_image(0, 0, 1000, 500, 1000, 1000) is False
    # box nhỏ bình thường -> giữ
    assert covers_most_of_image(100, 100, 300, 300, 1000, 1000) is False
