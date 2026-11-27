"""Engine registry: name -> factory. The name is the CLI argument and the results file name."""

import platform

from .base import Engine, Output


def _vlm(name):
    from . import vlm

    on_mac = platform.system() == "Darwin"
    return vlm.MLXVLM(name) if on_mac else vlm.VLLMVLM(name)


def _ocr(cls_name):
    def make():
        from . import ocr

        return getattr(ocr, cls_name)()

    return make


def _got():
    from .vlm import GOT

    return GOT()


ENGINES = {
    "tess": _ocr("Tesseract"),
    "easyocr": _ocr("EasyOCR"),
    "doctr": _ocr("DocTR"),
    "got20": _got,
    "smolvlm": lambda: _vlm("smolvlm"),
    "qwen20vl": lambda: _vlm("qwen20vl"),
    "qwen25vl": lambda: _vlm("qwen25vl"),
}
KIND = {
    "tess": "OCR",
    "easyocr": "OCR",
    "doctr": "OCR",
    "got20": "OCR-VLM",
    "smolvlm": "VLM",
    "qwen20vl": "VLM",
    "qwen25vl": "VLM",
}


def load(name: str) -> Engine:
    return ENGINES[name]()


__all__ = ["ENGINES", "KIND", "Engine", "Output", "load"]
