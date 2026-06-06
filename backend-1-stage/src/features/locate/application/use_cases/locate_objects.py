"""Use Case điều phối định vị vật thể: infer VLM -> parse <ref>/<box>."""

from dataclasses import dataclass, field

from PIL import Image

from src.core.logging import logger
from src.features.locate.domain.entities.located_object import LocatedObject
from src.features.locate.domain.interfaces.vlm_engine import IVlmEngine
from src.features.locate.domain.services.ref_box_parser import parse_ref_boxes


@dataclass
class LocateObjectsCommand:
    """Input cho use case định vị.

    Attributes:
        image (Image.Image): Ảnh RGB đầu vào.
        prompt (str): Câu lệnh định vị (vd "find: cat, dog").
    """

    image: Image.Image
    prompt: str


@dataclass
class LocateObjectsResult:
    """Kết quả use case — giữ raw_output vì API cũ trả về cho client debug.

    Attributes:
        raw_output (str): Text gốc model sinh ra.
        objects (list[LocatedObject]): Vật thể parse được (có thể rỗng).
    """

    raw_output: str
    objects: list[LocatedObject] = field(default_factory=list)


@dataclass
class LocateObjectsUseCase:
    """Thin orchestrator: gọi engine rồi parse, không chứa logic khác.

    Attributes:
        vlm_engine (IVlmEngine): Backend VLM (MLX) được inject.
    """

    vlm_engine: IVlmEngine

    def execute(self, command: LocateObjectsCommand) -> LocateObjectsResult:
        """Chạy định vị trên một ảnh (blocking — controller tự đưa vào executor).

        Args:
            command (LocateObjectsCommand): Ảnh + prompt.

        Returns:
            LocateObjectsResult: Raw output + danh sách vật thể.
        """
        logger.info(f"[LocateObjects] prompt={command.prompt[:60]!r}")
        output = self.vlm_engine.infer(command.image, command.prompt)
        logger.debug(f"[LocateObjects] raw output: {output!r}")
        return LocateObjectsResult(
            raw_output=output,
            objects=parse_ref_boxes(output, command.prompt),
        )
