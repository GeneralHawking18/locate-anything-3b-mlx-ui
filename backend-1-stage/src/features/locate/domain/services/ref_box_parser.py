"""Parser thuần: ghép mỗi <box> với <ref> đứng TRƯỚC gần nhất trong output VLM.

Hỗ trợ cả hai dạng output:
  - <ref>label</ref><box>...</box><box>...</box>   (1 ref, nhiều box)
  - <ref>label1</ref><box>...</box><ref>label2</ref><box>...</box>
Không có <ref> nào -> dùng prompt làm nhãn fallback.

Lưu ý: thứ tự unpack 4 group của BOX_RE giữ nguyên theo code cũ
(group1->xmin, group2->ymin, group3->xmax, group4->ymax) — KHÔNG đổi.
Tên group có vẻ mâu thuẫn với tài liệu model (doc viết <box><ymin><xmin>…),
nhưng annotator tiêu thụ đúng với tên này (x1 = xmin * w / 1000) và output
đã được xác minh khớp với frontend — đổi tên sẽ hoán vị trục x/y lúc render.
"""

import re

from src.features.locate.domain.entities.located_object import LocatedObject

REF_RE = re.compile(r"<ref>(.*?)</ref>")
BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def parse_ref_boxes(output: str, prompt: str) -> list[LocatedObject]:
    """Parse output text của VLM thành danh sách LocatedObject.

    Args:
        output (str): Text model sinh ra (chứa tag <ref>/<box>).
        prompt (str): Prompt gốc — dùng làm nhãn fallback khi thiếu <ref>.

    Returns:
        list[LocatedObject]: Rỗng nếu output không có <box> nào.
    """
    refs = [(m.end(), m.group(1).strip()) for m in REF_RE.finditer(output)]
    boxes = [
        (m.start(), int(m.group(1)), int(m.group(2)),
         int(m.group(3)), int(m.group(4)))
        for m in BOX_RE.finditer(output)
    ]
    if not boxes:
        return []

    default_label = prompt[:40] if prompt else "object"
    results = []
    for box_pos, xmin, ymin, xmax, ymax in boxes:
        # <ref> gần nhất có tag đóng đứng trước <box> này
        label = default_label
        for ref_end, ref_label in reversed(refs):
            if ref_end <= box_pos:
                label = ref_label or default_label
                break
        results.append(LocatedObject(
            label=label[:40], confidence=None,
            xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
        ))
    return results
