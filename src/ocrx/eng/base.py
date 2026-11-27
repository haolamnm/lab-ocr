"""The one interface every engine implements. Engines only turn images into text."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass
class Output:
    text: str
    n_tokens: int | None = None  # generated tokens (VLMs only); None for classic OCR


class Engine:
    name: str = ""  # registry key, also the results file name
    model_id: str = ""  # human-readable model + precision, goes into the report
    batch_size: int = 1  # pages per transcribe() call in a full run

    def transcribe(self, paths: list[Path]) -> list[Output]:
        raise NotImplementedError


def load_rgb(path, max_pixels=None) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
    if max_pixels and im.width * im.height > max_pixels:
        s = (max_pixels / (im.width * im.height)) ** 0.5
        im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    return im


def reading_order(boxes) -> str:
    """boxes: (x0, y0, x1, y1, text). Lines by vertical overlap, then left to right."""
    boxes = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    lines, cur = [], []
    for b in boxes:
        if cur:
            cy = sum((c[1] + c[3]) / 2 for c in cur) / len(cur)
            h = sum(c[3] - c[1] for c in cur) / len(cur)
            if abs((b[1] + b[3]) / 2 - cy) > 0.5 * h:
                lines.append(cur)
                cur = []
        cur.append(b)
    if cur:
        lines.append(cur)
    return "\n".join(" ".join(b[4] for b in sorted(line, key=lambda b: b[0])) for line in lines)
