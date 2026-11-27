"""Locked experiment settings. Change values here only."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"
SPLITS = ROOT / "splits"
RESULTS = Path(os.environ.get("OCRX_RESULTS", ROOT / "results"))
PREDS = RESULTS / "preds"
TABLES = RESULTS / "tables"

HF_REPO = "kpurkayastha/OPRB"
SEED = 42
SAMPLE_FRACTION = 0.25
LEGACY_SIZE = 1000
CLN_SIZE = 500
LAT_SIZE = 100

OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)
MAX_NEW_TOKENS = 2048
VLM_MAX_PIXELS = 1280 * 28 * 28

LOOP_NGRAM = 8
LOOP_REPEATS = 3
BOOTSTRAP_RESAMPLES = 1000
