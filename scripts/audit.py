"""Audit every prediction file before the GPU box is destroyed and before any number goes into the report.

uv run python scripts/audit.py [results/vast] [--samples 3]   exits 1 on any hard failure.

Hard failures: missing or extra pages, error rows, rows whose engine/pass disagree with their file, chat or prompt
artifacts in a transcript, lat files that are short, duplicated or have non-positive times.
Soft flags (printed, model behaviour): empty, under 5 words, box collapse, token cap, over 3x the reference length.
"""

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from ocrx import cfg, score
from ocrx.data import load_split
from ocrx.run import Pred

ENGINES = ("tess", "easyocr", "doctr", "got20", "smolvlm", "qwen20vl", "qwen25vl")
VLMS = {"got20", "smolvlm", "qwen20vl", "qwen25vl"}
ARTIFACT = re.compile(
    r"<\|im_(start|end)\|>|<\|endoftext\|>|<image>|<\|vision_|<end_of_utterance>"
    r"|^\s*assistant\b|Transcribe all text visible",
    re.I | re.M,
)


def rows(p: Path) -> tuple[dict[str, Pred], int]:
    out: dict[str, Pred] = {}
    n = 0
    for line in p.open():
        if line.strip():
            n += 1
            r = Pred.from_json(line)
            out[r.page.sample_id] = r
    return out, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(cfg.RESULTS))
    ap.add_argument("--samples", type=int, default=3)
    a = ap.parse_args()
    root = Path(a.root) / "preds"
    want = {"dmg": {p.sample_id for p in load_split("main")}, "cln": {p.sample_id for p in load_split("cln")}}
    rng = random.Random(cfg.SEED)
    hard: list[str] = []
    head = ("engine", "pass", "pages", "miss", "extra", "err", "art", "empty", "<5w", "box", "cap", ">3x", "f1")
    print(f"{head[0]:9} {head[1]:4} " + " ".join(f"{h:>5}" for h in head[2:]))
    for e in ENGINES:
        for ps in ("dmg", "cln"):
            f = root / ps / f"{e}.jsonl"
            r, _ = rows(f) if f.exists() else ({}, 0)
            ok = [x for x in r.values() if x.status == "ok"]
            miss, extra = len(want[ps] - set(r)), len(set(r) - want[ps])
            err = len(r) - len(ok)
            wrong = sum(x.engine != e or x.pass_ != ps or x.spp <= 0 for x in r.values())
            art = [x for x in ok if ARTIFACT.search(x.text or "")]
            notok = sum(e in VLMS and x.n_tokens is None for x in ok)
            empty = sum(not (x.text or "").strip() for x in ok)
            short = sum(len((x.text or "").split()) < 5 for x in ok)
            box = sum(score.boxed(x.text or "") for x in ok)
            cap = sum((x.n_tokens or 0) >= cfg.MAX_NEW_TOKENS for x in ok)
            long = sum(len((x.text or "").split()) > 3 * max(1, len(x.page.gt_tokens())) for x in ok)
            f1 = statistics.fmean(score.recog(x.page.gt_text(), x.text or "").f1 for x in ok) if ok else float("nan")
            print(
                f"{e:9} {ps:4} {len(r):5} {miss:5} {extra:5} {err:5} {len(art):5} {empty:5} {short:5} "
                f"{box:5} {cap:5} {long:5} {f1:5.3f}"
            )
            for what, n in (("missing", miss), ("extra", extra), ("error", err), ("wrong field", wrong)):
                if n:
                    hard.append(f"{e}/{ps}: {n} {what} rows")
            if art:
                hard.append(f"{e}/{ps}: {len(art)} rows with chat/prompt artifacts, e.g. {(art[0].text or '')[:80]!r}")
            if notok:
                hard.append(f"{e}/{ps}: {notok} VLM rows without n_tokens")
            if err:
                errs = Counter((x.error or "")[:60] for x in r.values() if x.status != "ok")
                print("          errors:", errs.most_common(2))
    lat = root / "lat"
    for e in ENGINES:
        f = lat / f"{e}.jsonl"
        recs = [json.loads(line) for line in f.open() if line.strip()] if f.exists() else []
        ids = [x["sample_id"] for x in recs]
        secs = [x["sec"] for x in recs]
        if len(set(ids)) != 100 or len(ids) != 100:
            hard.append(f"lat {e}: {len(ids)} rows, {len(set(ids))} unique pages (want 100)")
        elif min(secs) <= 0:
            hard.append(f"lat {e}: non-positive time")
        else:
            med = statistics.median(secs)
            print(f"lat {e:9} mean {statistics.fmean(secs):6.2f}s  median {med:6.2f}s  max {max(secs):6.2f}s")
    print("\nsamples (seeded):")
    for e in ENGINES:
        f = root / "dmg" / f"{e}.jsonl"
        if not f.exists():
            continue
        ok = [x for x in rows(f)[0].values() if x.status == "ok"]
        for x in rng.sample(ok, min(a.samples, len(ok))):
            m = score.recog(x.page.gt_text(), x.text or "")
            print(f"\n[{e}] {x.page.sample_id[:60]}  f1={m.f1:.2f} cer={m.cer:.2f} tok={x.n_tokens}")
            print("  GT  :", re.sub(r"\s+", " ", x.page.gt_text())[:160])
            print("  PRED:", re.sub(r"\s+", " ", x.text or "")[:160])
    print()
    for h in hard:
        print("FAIL", h)
    print(f"{'FAIL' if hard else 'PASS'}: {len(hard)} hard failures")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
