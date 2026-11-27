# Changelog

Semantic versioning. Until 1.0.0 (the submitted report), MINOR may change locked settings. Every prediction row records the `v` that produced it.

- **MAJOR**: a locked setting changes (splits, prompt, decoding, metric definitions); earlier results are no longer comparable.
- **MINOR**: a new capability that leaves results unchanged (engine backend, command, figure, report section).
- **PATCH**: a fix or docs change that leaves results unchanged.

## 0.5.0

- GPU host: gcc and Python headers for Triton, in-process Inductor compile, `libgl1` for OpenCV, no video profiling in vLLM.
- GOT-OCR2: vision encoder runs in chunks of 8 (identical outputs; batch 64 no longer asks for 24 GiB); `n_tokens` stops at the first end token (it counted padding, so every row read 2,048); `scripts/fix_got_tokens.py` recounts older rows.
- Runs resume over failed rows, a batch that runs out of memory splits in half, a failed batch prints `!!!`; `OCRX_RANGE` slices a split across hosts.
- `vast.sh`: `stat`, `lite`, `$VAST_GPU`, `$VAST_ENV`; `scripts/vast_probe.sh` host health line; dead-man guard.
- `scripts/audit.py` checks every engine and pass before a box is destroyed; `scripts/final.sh` runs audit, agg, tables, figures and the PDF.
- `ocrx tex` writes report tables; `ocrx fig` draws figures; `box` (box-collapse rate) and `rvis` diagnostics in `agg`.
- Kaggle T4 timing kernel (`just t4`), `scripts/maceta.py` for the Mac; `docs/journey.md` (143 h T4, 96 h M5, 16.6 h RTX 5090 batch 1, 1.5 h batched).
- `scripts/xcheck.py` checks the metric code against rapidfuzz and a plain word count, and every table value against the raw rows.
- Report: `report/main.tex` (3 pages) with tables, figure and prose built from the audited run; results stay local (`results/` ignored).

## 0.4.0

- Typed records: `Page`, `Pred`, `Lat`, `Probe`, `Recog`, `Spec`, `VLM` (frozen, slotted dataclasses), `Box` (NamedTuple); `Literal` for categories, passes, splits, parts and kinds; `Engine` is a `Protocol`.
- Prediction files now nest the page under `page` and store the transcript as `text`; `scripts/import_mac_run.py` writes the new format.
- `just check` rejects divider comments in every tracked file; the last one is gone.
- Splits regenerate byte-identical; Mac-run metrics unchanged.

## 0.3.1

- Removed banner comments; `just check` now rejects them.

## 0.3.0

- `ocrx --version`; prediction, latency and probe rows record `v`.
- Plan rewritten as a short paper (`docs/plan.html`).
- `CHANGELOG.md` and the versioning rule.

## 0.2.0

- vast.ai driver (`scripts/vast.sh`, `just vast …`) and the GPU-host run script.
- `ocrx probe`: batch-1 vs batched speed and output match, the gate before a full run.
- `OCRX_RESULTS` selects the results root; the GPU run lands in `results/vast/`.
- Fix: Tesseract was called by its engine name after the rename; `model_id` now reports the installed version.

## 0.1.0

- `ocrx` package, CLI and `justfile`; stack uv, ruff, ty.
- Frozen splits: `main` 2,250, `cln` 500, `lat` 100 pages.
- Ten locked metrics (`docs/metrics.md`).
- Engines: Tesseract, EasyOCR, docTR, GOT-OCR 2.0 (transformers), SmolVLM, Qwen2-VL, Qwen2.5-VL (MLX on macOS, vLLM elsewhere).
