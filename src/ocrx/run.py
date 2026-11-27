"""Resumable runs. One JSONL record per page in results/preds/<pass>/<engine>.jsonl."""

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from . import __version__, cfg, eng
from .data import Page, Pass, load_split
from .eng.base import Output


@dataclass(frozen=True, slots=True)
class Pred:
    page: Page
    engine: str
    model_id: str
    v: str
    pass_: Pass
    batch: int
    spp: float
    status: Literal["ok", "error"]
    text: str | None = None
    n_tokens: int | None = None
    error: str | None = None

    @classmethod
    def from_json(cls, line: str) -> "Pred":
        d = json.loads(line)
        return cls(page=Page(**d.pop("page")), **d)


@dataclass(frozen=True, slots=True)
class Lat:
    sample_id: str
    engine: str
    v: str
    sec: float


@dataclass(frozen=True, slots=True)
class Probe:
    engine: str
    v: str
    n: int
    batch: int
    pps_1: float
    pps_batch: float
    identical: int
    mean_cer_diff: float
    eta_h: float


def path(pass_: Pass | Literal["lat"], name: str) -> Path:
    return cfg.PREDS / pass_ / f"{name}.jsonl"


def read(pass_: Pass, name: str) -> list[Pred]:
    p = path(pass_, name)
    rows = [Pred.from_json(line) for line in p.open() if line.strip()] if p.exists() else []
    return list({r.page.sample_id: r for r in rows}.values())


def read_lat(name: str) -> list[Lat]:
    p = path("lat", name)
    return [Lat(**json.loads(line)) for line in p.open() if line.strip()] if p.exists() else []


def append(p: Path, record: object) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")  # ty: ignore[invalid-argument-type]


def split(m: eng.Engine, paths: list[Path]) -> list[Output]:
    try:
        return list(m.transcribe(paths))
    except Exception as e:
        if "out of memory" not in str(e) or len(paths) == 1:
            raise
        import torch

        torch.cuda.empty_cache()
        h = len(paths) // 2
        return split(m, paths[:h]) + split(m, paths[h:])


def run(name: str, pass_: Pass = "dmg", limit: int | None = None) -> None:
    pages = load_split("cln" if pass_ == "cln" else "main")[:limit]
    if r := os.environ.get("OCRX_RANGE"):  # a:b slice of the split, to share one engine across hosts
        lo, hi = (int(x) if x else None for x in r.split(":"))
        pages = pages[lo:hi]
    done = {p.page.sample_id for p in read(pass_, name) if p.status == "ok"}
    todo = [p for p in pages if p.sample_id not in done][:: -1 if os.environ.get("OCRX_REV") else 1]
    print(f"{name}/{pass_}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    m = eng.load(name)
    start, n = time.perf_counter(), 0
    for i in range(0, len(todo), m.batch_size):
        batch = todo[i : i + m.batch_size]
        t = time.perf_counter()
        try:
            outs, err = split(m, [p.image(pass_) for p in batch]), None
        except Exception as e:
            outs, err = [None] * len(batch), repr(e)
        spp = (time.perf_counter() - t) / len(batch)
        for page, o in zip(batch, outs, strict=True):
            rec = Pred(page, name, m.model_id, __version__, pass_, len(batch), spp, "error", error=err)
            append(path(pass_, name), rec if o is None else replace(rec, status="ok", text=o.text, n_tokens=o.n_tokens))
        n += len(batch)
        print(f"{n}/{len(todo)} {n / (time.perf_counter() - start):.2f} pages/s", flush=True)
        if err:
            print(f"!!! {name}/{pass_} batch failed: {err[:200]}", flush=True)


def lat(name: str) -> None:
    """Batch-1 seconds per page on the lat split, after one untimed warm-up page."""
    m = eng.load(name)
    pages = load_split("lat")
    m.transcribe([pages[0].image()])
    path("lat", name).unlink(missing_ok=True)
    for p in pages:
        t = time.perf_counter()
        m.transcribe([p.image()])
        append(path("lat", name), Lat(p.sample_id, name, __version__, time.perf_counter() - t))
    print(f"{name}: lat written for {len(pages)} pages", flush=True)


def probe(name: str, n: int = 32) -> Probe:
    """Gate before a full run: batch-1 vs batched speed on n lat pages, and whether outputs match."""
    from jiwer import cer

    m = eng.load(name)
    paths = [p.image() for p in load_split("lat")[:n]]
    m.transcribe(paths[:1])
    t = time.perf_counter()
    one = [m.transcribe([p])[0].text for p in paths]
    pps_1 = n / (time.perf_counter() - t)
    t = time.perf_counter()
    many = [o.text for i in range(0, n, m.batch_size) for o in m.transcribe(paths[i : i + m.batch_size])]
    pps_b = n / (time.perf_counter() - t)
    diffs = [cer(a, b) if a.strip() else float(bool(b.strip())) for a, b in zip(one, many, strict=True)]
    runs = len(load_split("main")) + len(load_split("cln"))
    rec = Probe(name, __version__, n, m.batch_size, pps_1, pps_b, diffs.count(0.0), sum(diffs) / n, runs / pps_b / 3600)
    append(cfg.RESULTS / "probe.jsonl", rec)
    print(json.dumps(asdict(rec)), flush=True)
    return rec
