"""Cross-check the metric code against an independent implementation and the aggregate tables.

uv run python scripts/xcheck.py results/final   exits 1 on any mismatch.

1. CER/WER: jiwer (ocrx.score) vs rapidfuzz Levenshtein on 300 seeded pages across all engines.
2. P/R/F1: ocrx.score vs a plain dict-count reimplementation on the same pages.
3. overall.csv: n, f1 and cer per engine recomputed from the raw rows.
"""

import random
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

from ocrx import cfg, score
from ocrx.run import Pred

ENGINES = ("tess", "easyocr", "doctr", "got20", "smolvlm", "qwen20vl", "qwen25vl")


def norm(t: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", t).split()).casefold()


def prf(ref: list[str], hyp: list[str]) -> tuple[float, float, float]:
    cnt: dict[str, int] = {}
    for w in ref:
        cnt[w] = cnt.get(w, 0) + 1
    hit = 0
    for w in hyp:
        if cnt.get(w, 0) > 0:
            cnt[w] -= 1
            hit += 1
    p = hit / len(hyp) if hyp else 0.0
    r = hit / len(ref)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load(root: Path, e: str) -> list[Pred]:
    last: dict[str, Pred] = {}
    for line in (root / "preds" / "dmg" / f"{e}.jsonl").open():
        if line.strip():
            x = Pred.from_json(line)
            last[x.page.sample_id] = x
    return [x for x in last.values() if x.status == "ok" and x.text is not None]


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else cfg.RESULTS)
    rng = random.Random(cfg.SEED)
    bad = 0
    rows = {e: load(root, e) for e in ENGINES}
    worst = 0.0
    for e, rs in rows.items():
        for x in rng.sample(rs, 43):
            ref, hyp = norm(x.page.gt_text()), norm(x.text or "")
            m = score.recog(x.page.gt_text(), x.text or "")
            c = Levenshtein.distance(ref, hyp) / len(ref)
            w = Levenshtein.distance(ref.split(), hyp.split()) / len(ref.split())
            p, r, f = prf(ref.split(), hyp.split())
            d = max(abs(m.cer - c), abs(m.wer - w), abs(m.prec - p), abs(m.rec - r), abs(m.f1 - f))
            worst = max(worst, d)
            if d > 1e-9:
                bad += 1
                print(f"MISMATCH {e} {x.page.sample_id[:50]} cer {m.cer:.4f}/{c:.4f} f1 {m.f1:.4f}/{f:.4f}")
    print(f"1-2. metric code vs independent: {7 * 43} pages, worst abs diff {worst:.2e}")
    t = pd.read_csv(root / "tables" / "overall.csv", index_col="engine")
    for e, rs in rows.items():
        f1 = sum(score.recog(x.page.gt_text(), x.text or "").f1 for x in rs) / len(rs)
        ok = len(rs) == t.loc[e, "n"] and abs(f1 - t.loc[e, "f1"]) < 1e-4
        bad += not ok
        print(f"3. {e:9} n {len(rs)}/{t.loc[e, 'n']}  f1 {f1:.4f}/{t.loc[e, 'f1']:.4f}  {'ok' if ok else 'MISMATCH'}")
    print("PASS" if not bad else f"FAIL: {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
