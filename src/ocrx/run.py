"""Resumable runs: one JSONL row per page in results/preds/<pass>/<engine>.jsonl."""

import json
import time

from . import __version__, cfg, data, eng


def pred_path(pass_: str, name: str):
    return cfg.PREDS / pass_ / f"{name}.jsonl"


def read_preds(pass_: str, name: str) -> list[dict]:
    p = pred_path(pass_, name)
    return [json.loads(line) for line in p.open() if line.strip()] if p.exists() else []


def run(name: str, pass_: str = "dmg", split: str = "main", limit: int | None = None):
    pages = data.load_split(split)[:limit]
    out = pred_path(pass_, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["sample_id"] for r in read_preds(pass_, name)}
    todo = [p for p in pages if p["sample_id"] not in done]
    print(f"{name}/{pass_}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    m = eng.load(name)
    t_run, n = time.perf_counter(), 0
    with out.open("a") as f:
        for i in range(0, len(todo), m.batch_size):
            batch = todo[i : i + m.batch_size]
            t = time.perf_counter()
            try:
                outs, err = m.transcribe([data.image_path(p, pass_) for p in batch]), None
            except Exception as e:
                outs, err = [None] * len(batch), repr(e)
            spp = (time.perf_counter() - t) / len(batch)
            for p, o in zip(batch, outs, strict=True):
                row = dict(p, engine=name, model_id=m.model_id, v=__version__, pass_=pass_, batch=len(batch), spp=spp)
                row |= (
                    {"status": "error", "error": err}
                    if o is None
                    else {"status": "ok", "prediction": o.text, "n_tokens": o.n_tokens}
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += len(batch)
            print(f"{n}/{len(todo)} {n / (time.perf_counter() - t_run):.2f} pages/s", flush=True)


def lat(name: str):
    """tlat: batch-1 seconds per page on splits/lat.csv, after one untimed warm-up page."""
    m = eng.load(name)
    pages = data.load_split("lat")
    m.transcribe([data.image_path(pages[0])])
    out = pred_path("lat", name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for p in pages:
            t = time.perf_counter()
            m.transcribe([data.image_path(p)])
            f.write(
                json.dumps(
                    {"sample_id": p["sample_id"], "engine": name, "v": __version__, "sec": time.perf_counter() - t}
                )
                + "\n"
            )
    print(f"{name}: lat written for {len(pages)} pages", flush=True)


def probe(name: str, n: int = 32):
    """Gate before a full run: batch-1 vs batched speed on n lat pages, and whether outputs match."""
    from jiwer import cer

    m = eng.load(name)
    paths = [data.image_path(p) for p in data.load_split("lat")[:n]]
    m.transcribe(paths[:1])
    t = time.perf_counter()
    one = [m.transcribe([p])[0].text for p in paths]
    pps1 = n / (time.perf_counter() - t)
    t = time.perf_counter()
    many = [o.text for i in range(0, n, m.batch_size) for o in m.transcribe(paths[i : i + m.batch_size])]
    ppsb = n / (time.perf_counter() - t)
    diffs = [cer(a, b) if a.strip() else float(bool(b.strip())) for a, b in zip(one, many, strict=True)]
    hours = (len(data.load_split("main")) + len(data.load_split("cln"))) / ppsb / 3600
    row = {
        "engine": name,
        "v": __version__,
        "n": n,
        "batch": m.batch_size,
        "pps_1": pps1,
        "pps_batch": ppsb,
        "speedup": ppsb / pps1,
    }
    row |= {"identical": sum(d == 0 for d in diffs), "mean_cer_diff": sum(diffs) / n, "eta_h": hours}
    out = cfg.RESULTS / "probe.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
