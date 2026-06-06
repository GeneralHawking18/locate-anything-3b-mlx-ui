"""Tải subset COCO val2017 vào benchmark/data/ (cấu hình qua settings.BENCHMARK_DIR) (idempotent — chạy lại chỉ tải phần thiếu).

Usage: uv run python -m src.features.benchmark.infrastructure.download_coco [--num-images 300]
"""

import argparse
import json
import shutil
import zipfile

import httpx

from src.core.config import settings

DATA_DIR = settings.BENCHMARK_DIR / "data"
IMAGES_DIR = DATA_DIR / "val2017"
ANN_FILE = DATA_DIR / "instances_val2017.json"
ANN_ZIP_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_IN_ZIP = "annotations/instances_val2017.json"


def download_annotations() -> None:
    if ANN_FILE.exists():
        print(f"Annotations OK: {ANN_FILE}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print("Downloading annotations zip (~241MB)...")
        tmp = zip_path.with_suffix(".part")
        with httpx.stream("GET", ANN_ZIP_URL, follow_redirects=True,
                          timeout=120.0) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        tmp.rename(zip_path)
    print("Extracting instances_val2017.json...")
    tmp_ann = ANN_FILE.with_suffix(".json.part")
    with zipfile.ZipFile(zip_path) as z, z.open(ANN_IN_ZIP) as src, \
            open(tmp_ann, "wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp_ann.rename(ANN_FILE)
    zip_path.unlink()  # giải phóng 241MB sau khi đã lấy json cần dùng


def select_images(num_images: int) -> list[dict]:
    """N ảnh đầu tiên theo thứ tự image_id tăng dần (theo spec)."""
    data = json.loads(ANN_FILE.read_text())
    return sorted(data["images"], key=lambda im: im["id"])[:num_images]


def download_images(images: list[dict]) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    done = skipped = failed = 0
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        for im in images:
            path = IMAGES_DIR / im["file_name"]
            if path.exists():
                skipped += 1
                continue
            try:
                r = client.get(im["coco_url"])
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(path)
                done += 1
            except Exception as e:  # ảnh hỏng/timeout -> bỏ qua, benchmark sẽ log tiếp
                print(f"  FAILED {im['file_name']}: {e}")
                failed += 1
    print(f"Images: {done} downloaded, {skipped} already present, {failed} failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=300)
    args = parser.parse_args()
    download_annotations()
    download_images(select_images(args.num_images))


if __name__ == "__main__":
    main()
