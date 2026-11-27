"""The ten locked metrics (docs/metrics.md). Per-page values, macro-averaged by the caller."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from jiwer import cer, wer

from . import cfg


@dataclass(frozen=True, slots=True)
class Recog:
    cer: float
    wer: float
    prec: float
    rec: float
    f1: float


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def bag(text: str) -> Counter[str]:
    return Counter(normalize(text).split())


def recog(gt: str, pred: str) -> Recog:
    ref, hyp = normalize(gt), normalize(pred)
    if not ref:
        raise ValueError("empty reference")
    r, h = Counter(ref.split()), Counter(hyp.split())
    hit = (r & h).total()
    p = hit / h.total() if h else 0.0
    rc = hit / r.total()
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return Recog(float(cer(ref, hyp)), float(wer(ref, hyp)), p, rc, f1)


def dcost(f1_cln: Iterable[float], f1_dmg: Iterable[float]) -> float:
    return float(np.mean(np.fromiter(f1_cln, float) - np.fromiter(f1_dmg, float)))


def rcov(covered: list[str], pred: str) -> float | None:
    """None when the page has no covered word. Matching is position-free."""
    cov = bag(" ".join(covered))
    return (cov & bag(pred)).total() / cov.total() if cov else None


def looped(pred: str, n_tokens: int | None) -> bool:
    if n_tokens is not None and n_tokens >= cfg.MAX_NEW_TOKENS:
        return True
    w, n = normalize(pred).split(), cfg.LOOP_NGRAM
    grams = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return bool(grams) and max(grams.values()) >= cfg.LOOP_REPEATS


def ci95(values: Iterable[float | None], seed: int = cfg.SEED) -> tuple[float, float]:
    """Percentile bootstrap of the page mean."""
    v = np.array([x for x in values if x is not None], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(cfg.BOOTSTRAP_RESAMPLES, len(v)))
    lo, hi = np.quantile(v[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


BOX = re.compile(r"[\s(),\d]+")


def boxed(pred: str) -> bool:
    """Grounding-mode collapse: the output is only box coordinates like (10,10),(990,987)."""
    return bool(pred.strip()) and BOX.fullmatch(pred) is not None
