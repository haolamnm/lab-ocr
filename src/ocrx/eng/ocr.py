"""Classic OCR engines: Tesseract, EasyOCR, docTR."""

import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

from .base import Engine, Output, load_rgb, reading_order


def _tess1(path) -> str:
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    return subprocess.run(
        ["tesseract", str(path), "-", "-l", "eng", "--psm", "3"], capture_output=True, text=True, check=True, env=env
    ).stdout


class Tesseract(Engine):
    name = "tess"

    def __init__(self):
        ver = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split()[1]
        self.model_id = f"Tesseract {ver} (LSTM, eng, psm 3)"
        self.batch_size = os.cpu_count() or 1
        self.pool = ProcessPoolExecutor(self.batch_size)

    def transcribe(self, paths):
        return [Output(t) for t in self.pool.map(_tess1, paths)]


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class EasyOCR(Engine):
    name, model_id = "easyocr", "EasyOCR (CRAFT + CRNN, en)"

    def __init__(self):
        import easyocr

        dev = _device()
        self.r = easyocr.Reader(["en"], gpu={"cuda": True, "mps": "mps"}.get(dev, False), verbose=False)

    def transcribe(self, paths):
        out = []
        for p in paths:
            res = self.r.readtext(str(p))
            boxes = [
                (min(x for x, _ in q), min(y for _, y in q), max(x for x, _ in q), max(y for _, y in q), t)
                for q, t, _ in res
            ]
            out.append(Output(reading_order(boxes)))
        return out


class DocTR(Engine):
    name, model_id = "doctr", "docTR (db_resnet50 + crnn_vgg16_bn)"

    def __init__(self):
        from doctr.models import ocr_predictor

        self.dev = _device()
        self.batch_size = 32 if self.dev == "cuda" else 1
        self.p = ocr_predictor("db_resnet50", "crnn_vgg16_bn", pretrained=True).to(self.dev)

    def transcribe(self, paths):
        import numpy as np
        import torch

        with torch.inference_mode():
            doc = self.p([np.asarray(load_rgb(p)) for p in paths])
        return [Output(page.render()) for page in doc.pages]
