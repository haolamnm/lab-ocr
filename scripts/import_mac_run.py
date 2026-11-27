"""Convert the first Mac run (results/preds/<old engine>.jsonl, 1,000 pages) into results/preds/dmg/<engine>.jsonl.
Re-runnable. Delete once the Mac run is finished and imported."""

import json

from ocrx import cfg

NAMES = {
    "tesseract": "tess",
    "got_ocr2": "got20",
    "smolvlm_500m": "smolvlm",
    "qwen2vl_2b": "qwen20vl",
    "qwen25vl_3b": "qwen25vl",
}

for old in sorted(cfg.PREDS.glob("*.jsonl")):
    name = NAMES.get(old.stem, old.stem)
    new = cfg.PREDS / "dmg" / f"{name}.jsonl"
    new.parent.mkdir(parents=True, exist_ok=True)
    keep = {json.loads(line)["sample_id"] for line in new.open()} if new.exists() else set()
    rows = [json.loads(line) for line in old.open() if line.strip()]
    with new.open("a") as f:
        for r in rows:
            if r["sample_id"] in keep:
                continue
            row = {
                k: r[k] for k in ("category", "sample_id", "occlusion_type", "occlusion_density", "model_id", "status")
            }
            row |= {"engine": name, "pass_": "dmg", "batch": 1, "spp": r.get("latency_sec")}
            row |= {"prediction": r.get("prediction"), "n_tokens": r.get("generated_tokens"), "error": r.get("error")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{old.name} -> dmg/{name}.jsonl: {len(rows)} rows, {len(keep)} already there")
