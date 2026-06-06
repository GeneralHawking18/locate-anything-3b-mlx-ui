"""COCO 80-class mapping: index trong coco_classes.txt <-> category_id chính thức.

COCO dùng 91 id (1..90) nhưng chỉ 80 class thật — các id 12, 26, 29, 30, 45,
66, 68, 69, 71, 83 bị bỏ trống. CATEGORY_IDS liệt kê 80 id thật theo thứ tự
tăng dần, khớp từng dòng của coco_classes.txt.
"""

from src.core.config import settings

COCO_CLASSES_FILE = settings.labels_dir / "coco_classes.txt"

CATEGORY_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

NAMES = [
    line.strip()
    for line in COCO_CLASSES_FILE.read_text().splitlines()
    if line.strip()
]

NAME_TO_CATEGORY_ID = dict(zip(NAMES, CATEGORY_IDS))
CATEGORY_ID_TO_INDEX = {cid: i for i, cid in enumerate(CATEGORY_IDS)}
