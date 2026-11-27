"""Recount GOT-OCR2 n_tokens for rows written before v0.5.0, which counted padding (every row read 2048).

Re-tokenizes the decoded text with GOT's tokenizer; rows that hit the cap keep 2048. Idempotent.
uv run python scripts/fix_got_tokens.py results/vast
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from ocrx import cfg

tok = AutoTokenizer.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf")
assert tok is not None
root = Path(sys.argv[1] if len(sys.argv) > 1 else cfg.RESULTS) / "preds"
for f in (root / "dmg" / "got20.jsonl", root / "cln" / "got20.jsonl"):
    rows = [json.loads(line) for line in f.open() if line.strip()]
    fixed = 0
    for r in rows:
        if r["status"] == "ok" and r.get("text") is not None and (r.get("n_tokens") or 0) >= cfg.MAX_NEW_TOKENS:
            n = min(len(tok(r["text"], add_special_tokens=False).input_ids), cfg.MAX_NEW_TOKENS)
            fixed += n != r["n_tokens"]
            r["n_tokens"] = n
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(f)
    print(f"{f}: {len(rows)} rows, {fixed} recounted")
