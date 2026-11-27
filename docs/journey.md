# 96 h → 1.5 h

Lab 1: 7 models × 2,750 damaged pages, 45 h to deadline.

| GPU | run |
|---|---|
| NVIDIA T4, free (Kaggle), b=1 | 143 h |
| Apple M5, MLX, b=1 | 96 h |
| NVIDIA RTX 5090, b=1 | 16.6 h |
| NVIDIA RTX 5090, batched | 1.5 h |

## measure

ETA = Σ over 7 engines of (mean s/page) × 2,750 page runs (2,250 damaged + 500 clean). b=1 means one page at a time, one warm-up page dropped.

- **NVIDIA T4**: free Kaggle T4, `just t4` → `scripts/kaggle/t4eta.py`. 10 `lat` pages per engine, transformers, Qwen in 4-bit NF4 (as on the Mac).
- **Apple M5**: per-page `latency_sec` from the Mac run (`src/run.py`, MLX 4-bit) for Tesseract, docTR, EasyOCR, Qwen2.5-VL; `scripts/maceta.py` (same 10 `lat` pages as the T4) for GOT-OCR2 (53.6 s), SmolVLM (24.0 s), Qwen2-VL (26.5 s).
- **NVIDIA RTX 5090, b=1**: `ocrx lat`, 100 `lat` pages per engine. GOT-OCR2's timing overlapped its own batched rerun, so its 13.6 s is high.
- **NVIDIA RTX 5090, batched**: Σ batch time of the successful rows only (failed batches and reruns excluded, model load excluded); vLLM for the three general VLMs. EasyOCR shared the GPU with GOT-OCR2, so its share is slightly high.

## fast

- **batch**: vLLM, 256 pages in flight. Qwen2.5-VL 0.26 → 5.4 pages/s, 20×.
- **probe**: time b=1 vs batched, check outputs match, then run.
- **watch**: GPU 100% at 500 W, CPU idle. GPU-bound.
- **locked**: same prompt, image size, token cap. No FP8.

## broke

- vLLM needs gcc + Python headers; the CUDA runtime image has neither.
- Inductor's compile workers died; compile in-process.
- Editing a running script.
- `pkill -f` over ssh kills its own shell. A dead-man on the Mac destroys the box on a timer.

## gain

64× vs the Mac (96 h → 1.5 h). Qwen2.5-VL: 17.8 s → 0.19 s/page. $1.3 GPU spend.
