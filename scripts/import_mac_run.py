"""Convert the first Mac run (results/preds/<old name>.jsonl) into results/preds/dmg/<engine>.jsonl.
Re-runnable. Delete once the Mac run is finished and imported."""

import json

from ocrx import cfg
from ocrx.data import Page
from ocrx.run import Pred, append, path, read

NAMES = {
    "tesseract": "tess",
    "got_ocr2": "got20",
    "smolvlm_500m": "smolvlm",
    "qwen2vl_2b": "qwen20vl",
    "qwen25vl_3b": "qwen25vl",
}

for old in sorted(cfg.PREDS.glob("*.jsonl")):
    name = NAMES.get(old.stem, old.stem)
    done = {p.page.sample_id for p in read("dmg", name)}
    rows = [json.loads(line) for line in old.open() if line.strip()]
    for r in rows:
        if r["sample_id"] in done:
            continue
        page = Page(r["category"], r["sample_id"], r["occlusion_type"], r["occlusion_density"])
        pred = Pred(
            page,
            name,
            r["model_id"],
            "0.0.0",
            "dmg",
            1,
            r.get("latency_sec") or 0.0,
            r["status"],
            r.get("prediction"),
            r.get("generated_tokens"),
            r.get("error"),
        )
        append(path("dmg", name), pred)
    print(f"{old.name} -> dmg/{name}.jsonl: {len(rows)} rows, {len(done)} already there")
