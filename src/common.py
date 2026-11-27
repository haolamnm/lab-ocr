"""Sampling, ground truth and metrics. Metric code follows the course starter notebook,
except that OPRB GT rows have 10 tab fields (token, 4 bbox, 3 RGB, font, label), not 11."""

import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from jiwer import cer, wer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
SAMPLE_CSV = ROOT / "data" / "sample_1000.csv"
RESULTS = ROOT / "results"
SEED = 42
N_SAMPLE = 1000


def parse_meta(stem: str):
    parts = stem.split("__", 2)
    dens = parts[1] if len(parts) > 1 and re.fullmatch(r"\d+p\d+pct", parts[1]) else "none"
    return {"occlusion_type": parts[0], "occlusion_density": dens}


def all_pairs():
    pairs = []
    for cat in ("text", "nontext"):
        imgs = {p.stem: p for p in (DATA / cat / "img").glob("*.jpg")}
        gts = {p.stem: p for p in (DATA / cat / "gt").glob("*.txt")}
        for stem in sorted(imgs.keys() & gts.keys()):
            pairs.append(
                {
                    "category": cat,
                    "sample_id": stem,
                    "image_path": str(imgs[stem].relative_to(ROOT)),
                    "gt_path": str(gts[stem].relative_to(ROOT)),
                    **parse_meta(stem),
                }
            )
    return pairs


def draw_sample(pairs, n=N_SAMPLE, seed=SEED):
    """Uniform random sample of n pages from the full 9,000-page test set (seeded)."""
    return sorted(random.Random(seed).sample(pairs, n), key=lambda p: (p["category"], p["sample_id"]))


def read_gt_tokens(gt_path):
    tokens = []
    with open(gt_path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 10 and fields[0].strip():
                tokens.append(fields[0].strip())
    return tokens


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def bag_of_words_prf(ref: str, hyp: str):
    r, h = Counter(ref.split()), Counter(hyp.split())
    m = sum((r & h).values())
    rn, hn = sum(r.values()), sum(h.values())
    p = m / hn if hn else (1.0 if rn == 0 else 0.0)
    rc = m / rn if rn else (1.0 if hn == 0 else 0.0)
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


def compute_metrics(gt: str, pred: str):
    ref, hyp = clean_text(gt), clean_text(pred)
    if not ref:
        raise ValueError("empty GT")
    p, r, f1 = bag_of_words_prf(ref, hyp)
    return {
        "cer": float(cer(ref, hyp)),
        "wer": float(wer(ref, hyp)),
        "token_precision": p,
        "token_recall": r,
        "token_f1": f1,
        "gt_words": len(ref.split()),
        "pred_words": len(hyp.split()),
    }


assert compute_metrics("The cat sat", "The cat")["wer"] == 1 / 3
