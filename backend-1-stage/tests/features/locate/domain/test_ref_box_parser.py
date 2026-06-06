from src.features.locate.domain.services.ref_box_parser import parse_ref_boxes


def test_single_ref_single_box():
    out = "<ref>cat</ref><box><100><200><300><400></box>"
    objs = parse_ref_boxes(out, prompt="find: cat")
    assert len(objs) == 1
    o = objs[0]
    # giữ nguyên thứ tự unpack của code cũ: group1->xmin, group2->ymin...
    assert (o.label, o.xmin, o.ymin, o.xmax, o.ymax) == ("cat", 100, 200, 300, 400)
    assert o.confidence is None


def test_one_ref_many_boxes_share_label():
    out = "<ref>dog</ref><box><1><2><3><4></box><box><5><6><7><8></box>"
    objs = parse_ref_boxes(out, prompt="p")
    assert [o.label for o in objs] == ["dog", "dog"]


def test_many_ref_box_pairs_match_nearest_preceding_ref():
    out = ("<ref>cat</ref><box><1><2><3><4></box>"
           "<ref>dog</ref><box><5><6><7><8></box>")
    objs = parse_ref_boxes(out, prompt="p")
    assert [o.label for o in objs] == ["cat", "dog"]


def test_no_ref_falls_back_to_prompt_truncated_40():
    prompt = "x" * 60
    objs = parse_ref_boxes("<box><1><2><3><4></box>", prompt=prompt)
    assert objs[0].label == "x" * 40


def test_empty_prompt_falls_back_to_object():
    objs = parse_ref_boxes("<box><1><2><3><4></box>", prompt="")
    assert objs[0].label == "object"


def test_empty_ref_label_falls_back_to_prompt():
    objs = parse_ref_boxes("<ref></ref><box><1><2><3><4></box>", prompt="cat")
    assert objs[0].label == "cat"


def test_no_boxes_returns_empty():
    assert parse_ref_boxes("no boxes here", prompt="p") == []


def test_ref_after_box_is_ignored():
    # <ref> đứng SAU box không được gán cho box đó (guard ref_end <= box_pos)
    objs = parse_ref_boxes("<box><1><2><3><4></box><ref>late</ref>", prompt="PR")
    assert [o.label for o in objs] == ["PR"]


def test_leading_box_before_first_ref_falls_back_to_prompt():
    out = "<box><1><2><3><4></box><ref>cat</ref><box><5><6><7><8></box>"
    objs = parse_ref_boxes(out, prompt="PRMPT")
    assert [o.label for o in objs] == ["PRMPT", "cat"]
