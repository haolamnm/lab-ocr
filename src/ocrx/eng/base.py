from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from PIL import Image


@dataclass(frozen=True, slots=True)
class Output:
    text: str
    n_tokens: int | None = None


class Engine(Protocol):
    name: str
    model_id: str
    batch_size: int

    def transcribe(self, paths: Sequence[Path]) -> list[Output]: ...


class Box(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def load_rgb(path: Path, max_pixels: int | None = None) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
    if max_pixels and im.width * im.height > max_pixels:
        s = (max_pixels / (im.width * im.height)) ** 0.5
        im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    return im


def reading_order(boxes: list[Box]) -> str:
    """Group boxes into lines by vertical overlap, then read each line left to right."""
    lines: list[list[Box]] = []
    for b in sorted(boxes, key=lambda b: (b.cy, b.x0)):
        cur = lines[-1] if lines else []
        if cur and abs(b.cy - sum(c.cy for c in cur) / len(cur)) <= 0.5 * sum(c.y1 - c.y0 for c in cur) / len(cur):
            cur.append(b)
        else:
            lines.append([b])
    return "\n".join(" ".join(b.text for b in sorted(line, key=lambda b: b.x0)) for line in lines)
