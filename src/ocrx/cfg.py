"""Every locked experiment setting lives here. Change a value here, nowhere else."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"  # OPRB test set, extracted flat (git-ignored)
SPLITS = ROOT / "splits"  # sampled page IDs (committed)
RESULTS = Path(os.environ.get("OCRX_RESULTS", ROOT / "results"))  # results/vast holds the GPU run
PREDS = RESULTS / "preds"  # one JSONL per pass/engine
TABLES = RESULTS / "tables"
FIGS = ROOT / "report" / "fig"  # figures for the report (generated)

HF_REPO = "kpurkayastha/OPRB"
CATEGORIES = ("text", "nontext")  # 6,000 + 3,000 pages in the full test set
SEED = 42

# Splits (see docs/score.md). The 25% sample contains the earlier 1,000-page sample.
SAMPLE_FRACTION = 0.25  # 1,500 text + 750 nontext = 2,250 pages
LEGACY_SAMPLE_SIZE = 1000
CLN_SIZE = 500  # pages also run on their clean original (dcost)
LAT_SIZE = 100  # pages timed at batch size 1 (Inference Time)

# Decoding: identical for every model and engine.
OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)
MAX_NEW_TOKENS = 2048
VLM_MAX_PIXELS = 1280 * 28 * 28  # same image budget as the course starter notebook

LOOP_NGRAM, LOOP_REPEATS = 8, 3  # loop = cap hit, or some 8-gram repeated >= 3 times
BOOTSTRAP_RESAMPLES = 1000

PASSES = ("dmg", "cln")
