"""Mac M5 counterpart of scripts/kaggle/t4eta.py: batch-1 s/page on the same 10 `lat` pages, projected to 2,750 runs.

uv run python scripts/maceta.py got20 smolvlm qwen20vl
"""

import json
import sys
import time

from ocrx import eng
from ocrx.data import load_split

RUNS = 2750
pages = [p.image() for p in load_split("lat")[::10]]
for name in sys.argv[1:]:
    m = eng.load(name)
    m.transcribe([pages[0]])
    t = time.perf_counter()
    for p in pages:
        m.transcribe([p])
    spp = (time.perf_counter() - t) / len(pages)
    print(
        json.dumps({"engine": name, "n": len(pages), "spp": round(spp, 3), "eta_h": round(spp * RUNS / 3600, 2)}),
        flush=True,
    )
    del m
