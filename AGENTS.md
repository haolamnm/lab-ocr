# ocrx

Benchmark of 7 pretrained OCR engines and small VLMs on occluded document pages (OPRB test set), for NLP Lab#01. Deliverable: one PDF report under 4 A4 pages, due 2026-11-30 23:59. Plan: `docs/plan.html`. Metric definitions: `docs/metrics.md`.

## Commands

Stack: uv, Python 3.12, ruff, ty, just.

Run `just` to list recipes (`justfile`). Main ones:

```sh
just setup                 # uv sync (Mac includes mlx-vlm)
just check                 # pytest, ruff, ty; no GPU or network; run before every commit
just fetch                 # OPRB test set into data/raw
just split                 # regenerate splits/*.csv (frozen; only if cfg changes)
just run <engine> [cln]    # resumable; results/preds/{dmg,cln}/<engine>.jsonl
just lat <engine>          # batch-1 latency on splits/lat.csv
just all                   # every engine: dmg, cln, lat
just agg                   # recompute every metric -> results/tables/*.csv
```

Each recipe calls the `ocrx` CLI (`src/ocrx/cli.py`).

Engines: `tess easyocr doctr got20 smolvlm qwen20vl qwen25vl` (registry in `src/ocrx/eng/__init__.py`).

## GPU host (vast.ai)

Put `VAST_HOST=root@<host>` and `VAST_PORT=<port>` in `.vast.env` (git-ignored), then:
`just vast push` → `setup` (apt tesseract, uv, `uv pip install vllm`) → `fetch` → `probe` (gate: batched ≥ 3× batch-1 for VLMs, outputs match, `eta_h` ≤ 4) → `run` (tmux; `tail` to follow) → `pull` → `just agg-vast`.
On the host `UV_NO_SYNC=1` is set so `uv run` keeps the separately installed vLLM. Results land in `results/vast/` locally; `results/preds/` stays the Mac run.
- Probe **every** engine on the host before the full run (`ocrx probe <e>` for all 7), not one: in v0.4.0 GOT-OCR2 OOM'd, docTR/EasyOCR lacked `libgl1`, and it surfaced only mid-run.
- Arm `scripts/vast_deadman.sh <id> <epoch>` on the Mac for every instance. Watch with `vast.sh stat` (rows and errors per file) and `scripts/vast_probe.sh`; pull every 30 s.
- Destroy only after `scripts/audit.py results/vast` exits 0. Then `sh scripts/final.sh` builds tables, figures and `report/main.pdf`.

## Layout

- `src/ocrx/cfg.py`: every locked setting (seed, split sizes, prompt, token cap, image budget). Change values only here.
- `src/ocrx/data.py`: download, page pairing, GT and annotation parsing, splits.
- `src/ocrx/score.py`: the 10 metrics; must match `docs/metrics.md`.
- `src/ocrx/eng/`: one `Engine.transcribe(paths) -> list[Output]` per backend. On macOS VLMs use MLX, elsewhere vLLM.
- `src/ocrx/run.py`: resumable runs and batch-1 latency. Stores raw predictions only; metrics are computed in `agg.py`.
- `splits/`: committed. `data/`, `results/`: git-ignored until final results exist.

## Rules

- Same prompt, decoding (greedy), image budget and token cap for every engine; only the backend may change. Record precision in `model_id`.
- Never edit predictions or tables by hand; rerun the command.
- Splits are frozen. `splits/main.csv` must keep containing the first 1,000-page sample.
- The repo is public: do not commit OPRB data, course handouts (`brief/`), or credentials.
- No AI attribution in commits, PRs or files.
- Typed throughout (`ty` must pass). Records are frozen, slotted dataclasses (`Page`, `Pred`, `Recog`, `Spec`) or a `NamedTuple` (`Box`); closed sets are `Literal`; engines satisfy the `Engine` protocol. No raw dicts or tuples between functions; plain dicts appear only at the JSON and DataFrame edges.
- No banner or divider comments (`# ----- section`); `just check` rejects them. Comments only where the code cannot say it.
- Versioning: semver, rules in `CHANGELOG.md`. Each release bumps `version` in `pyproject.toml`, adds a `CHANGELOG.md` entry, and gets a `vX.Y.Z` tag on its commit.

## Temporary

`src/run.py`, `src/common.py`, `src/run_all.sh` drive the first Mac run (1,000 pages, writes `results/preds/<engine>.jsonl`). When `results/run_all.log` ends with `all done`, run `uv run python scripts/import_mac_run.py`, then delete those three files, `scripts/import_mac_run.py`, `data/sample_1000.csv`, and this section.
