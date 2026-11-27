import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .base import Box, Output, load_rgb, reading_order


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cpus() -> int:
    """CPUs this process may use: the cgroup quota on rented containers, else the affinity mask."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def tesseract(path: Path) -> str:
    cmd = ["tesseract", str(path), "-", "-l", "eng", "--psm", "3"]
    env = os.environ | {"OMP_THREAD_LIMIT": "1"}
    return subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout


class Tesseract:
    name = "tess"

    def __init__(self) -> None:
        ver = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split()[1]
        self.model_id = f"Tesseract {ver} (LSTM, eng, psm 3)"
        self.batch_size = cpus() * 4
        self.pool = ProcessPoolExecutor(cpus())

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        return [Output(t) for t in self.pool.map(tesseract, paths)]


class EasyOCR:
    name = "easyocr"
    model_id = "EasyOCR (CRAFT + CRNN, en)"
    batch_size = 1

    def __init__(self) -> None:
        import easyocr

        dev = device()
        self.reader = easyocr.Reader(["en"], gpu={"cuda": True, "mps": "mps"}.get(dev, False), verbose=False)
        self.rec_batch = 64 if dev == "cuda" else 1

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        out = []
        for p in paths:
            boxes = []
            for quad, text, _ in self.reader.readtext(str(p), batch_size=self.rec_batch):
                xs, ys = [x for x, _ in quad], [y for _, y in quad]
                boxes.append(Box(min(xs), min(ys), max(xs), max(ys), text))
            out.append(Output(reading_order(boxes)))
        return out


class DocTR:
    name = "doctr"
    model_id = "docTR (db_resnet50 + crnn_vgg16_bn)"

    def __init__(self) -> None:
        from doctr.models import ocr_predictor

        dev = device()
        cuda = dev == "cuda"
        self.batch_size = 64 if cuda else 1
        self.predictor = ocr_predictor(
            "db_resnet50", "crnn_vgg16_bn", pretrained=True, det_bs=16 if cuda else 2, reco_bs=1024 if cuda else 128
        ).to(dev)

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        import numpy as np
        import torch

        with torch.inference_mode():
            doc = self.predictor([np.asarray(load_rgb(p)) for p in paths])
        return [Output(page.render()) for page in doc.pages]
