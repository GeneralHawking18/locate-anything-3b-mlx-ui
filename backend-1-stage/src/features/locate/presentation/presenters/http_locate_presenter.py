"""Pydantic schema + chuyển đổi entity -> JSON cho API locate."""

from dataclasses import asdict
from typing import Optional

from pydantic import BaseModel

from src.features.locate.domain.entities.located_object import LocatedObject


class LocateRequest(BaseModel):
    """Body của POST /api/locate — contract cũ giữ nguyên.

    Attributes:
        prompt (str): Câu lệnh định vị.
        image_url (str | None): URL ảnh.
        image_base64 (str | None): Ảnh base64.
    """

    prompt: str
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


def present_objects(objects: list[LocatedObject]) -> list[dict]:
    """LocatedObject -> dict, key cùng thứ tự model_dump() của schema cũ."""
    return [asdict(o) for o in objects]
