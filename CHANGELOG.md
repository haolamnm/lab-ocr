# Changelog

Semantic versioning. Until 1.0.0 (the submitted report), MINOR may change locked settings. Every prediction row records the `v` that produced it.

- **MAJOR**: a locked setting changes (splits, prompt, decoding, metric definitions); earlier results are no longer comparable.
- **MINOR**: a new capability that leaves results unchanged (engine backend, command, figure, report section).
- **PATCH**: a fix or docs change that leaves results unchanged.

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
