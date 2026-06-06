from PIL import Image

from src.features.locate.application.use_cases.locate_objects import (
    LocateObjectsCommand,
    LocateObjectsUseCase,
)


class FakeEngine:
    """IVlmEngine giả: trả output cố định, ghi lại prompt nhận được."""

    def __init__(self, output: str):
        self.output = output
        self.prompts = []

    def infer(self, image, prompt):
        self.prompts.append(prompt)
        return self.output


def test_execute_parses_engine_output_and_keeps_raw():
    engine = FakeEngine("<ref>cat</ref><box><100><200><300><400></box>")
    use_case = LocateObjectsUseCase(vlm_engine=engine)
    command = LocateObjectsCommand(
        image=Image.new("RGB", (10, 10)), prompt="find: cat"
    )

    result = use_case.execute(command)

    assert engine.prompts == ["find: cat"]
    assert result.raw_output == "<ref>cat</ref><box><100><200><300><400></box>"
    assert [o.label for o in result.objects] == ["cat"]


def test_execute_with_no_boxes_returns_empty_objects_but_raw_output():
    use_case = LocateObjectsUseCase(vlm_engine=FakeEngine("I see nothing"))
    command = LocateObjectsCommand(image=Image.new("RGB", (10, 10)), prompt="p")

    result = use_case.execute(command)

    assert result.objects == []
    assert result.raw_output == "I see nothing"
