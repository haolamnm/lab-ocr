"""Engine registry. The key is the CLI name and the results file name."""

import platform
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .base import Engine, Output

Kind = Literal["OCR", "OCR-VLM", "VLM"]


@dataclass(frozen=True, slots=True)
class Spec:
    kind: Kind
    make: Callable[[], Engine]


def _ocr(cls: str) -> Callable[[], Engine]:
    def make() -> Engine:
        from . import ocr

        return getattr(ocr, cls)()

    return make


def _vlm(name: str) -> Callable[[], Engine]:
    def make() -> Engine:
        from . import vlm

        return vlm.MLX(name) if platform.system() == "Darwin" else vlm.VLLM(name)

    return make


def _got() -> Engine:
    from .vlm import GOT

    return GOT()


ENGINES: dict[str, Spec] = {
    "tess": Spec("OCR", _ocr("Tesseract")),
    "easyocr": Spec("OCR", _ocr("EasyOCR")),
    "doctr": Spec("OCR", _ocr("DocTR")),
    "got20": Spec("OCR-VLM", _got),
    "smolvlm": Spec("VLM", _vlm("smolvlm")),
    "qwen20vl": Spec("VLM", _vlm("qwen20vl")),
    "qwen25vl": Spec("VLM", _vlm("qwen25vl")),
}


def load(name: str) -> Engine:
    return ENGINES[name].make()


__all__ = ["ENGINES", "Engine", "Kind", "Output", "Spec", "load"]
