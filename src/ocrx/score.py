"""The ten locked score. Formulas and notation match docs/score.md.

Per-page metrics are computed on normalized text (NFKC, collapsed whitespace, casefold) and
macro-averaged over pages, as in the course starter notebook.
"""

import re
import unicodedata
from collections import Counter

import numpy as np
from jiwer import cer as _cer
from jiwer import wer as _wer

from . import cfg


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def _bag(text: str) -> Counter:
    return Counter(normalize(text).split())


# ---------------------------------------------------------------- 1-5: recognition quality
def recog(gt: str, pred: str) -> dict:
    """CER, WER, Precision, Recall, F1 for one page.

    CER = (S+D+I)/N over characters, WER the same over words (can exceed 1).
    P = |W_hat ∩ W| / |W_hat|, R = |W_hat ∩ W| / |W|, F1 = 2PR/(P+R), with W, W_hat the
    multisets of reference and predicted words (order-free)."""
    ref, hyp = normalize(gt), normalize(pred)
    if not ref:
        raise ValueError("empty reference")
    r, h = Counter(ref.split()), Counter(hyp.split())
    m, nr, nh = sum((r & h).values()), sum(r.values()), sum(h.values())
    p = m / nh if nh else 0.0
    rc = m / nr
    return {
        "cer": float(_cer(ref, hyp)),
        "wer": float(_wer(ref, hyp)),
        "prec": p,
        "rec": rc,
        "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
        "ref_words": nr,
        "pred_words": nh,
    }


# ---------------------------------------------------------------- 7: damage cost
def dcost(f1_cln, f1_dmg) -> float:
    """ΔF1 = mean_i (F1_i^clean - F1_i^damaged), paired by page."""
    return float(np.mean(np.asarray(f1_cln) - np.asarray(f1_dmg)))


# ---------------------------------------------------------------- 8: covered-word recall
def rcov(covered_words: list[str], pred: str) -> float | None:
    """R_cov = |W_hat ∩ W_cov| / |W_cov| (multiset). None when the page has no covered word.
    Word matching is position-free, so a covered word also counts as found when the model
    emits the same word elsewhere; docs/score.md states this limit."""
    cov = Counter(normalize(" ".join(covered_words)).split())
    if not cov:
        return None
    return sum((cov & _bag(pred)).values()) / sum(cov.values())


# ---------------------------------------------------------------- 9: loop rate
def looped(pred: str, n_tokens: int | None) -> bool:
    """1[n_tokens >= cap  or  some word n-gram (n=8) occurs >= 3 times]."""
    if n_tokens is not None and n_tokens >= cfg.MAX_NEW_TOKENS:
        return True
    w = normalize(pred).split()
    n = cfg.LOOP_NGRAM
    if len(w) < n * cfg.LOOP_REPEATS:
        return False
    counts = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return max(counts.values()) >= cfg.LOOP_REPEATS


# ---------------------------------------------------------------- 10: efficiency
def thru(n_pages: int, wall_seconds: float) -> float:
    """Θ = N / T_wall, pages per second for a full batched run."""
    return n_pages / wall_seconds


# ---------------------------------------------------------------- uncertainty
def ci95(values, resamples=cfg.BOOTSTRAP_RESAMPLES, seed=cfg.SEED, level=0.95):
    """Percentile bootstrap CI of the page-mean: resample pages with replacement."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(resamples, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
