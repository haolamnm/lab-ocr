#!/bin/sh
# After the GPU run: snapshot pulled results, fix GOT token counts, audit, aggregate, tables, figures, PDF.
# Works on a copy (results/final) so the 30 s pull loop never races it.
set -eu
cd "$(dirname "$0")/.."
rm -rf results/final && mkdir -p results/final && cp -R results/vast/preds results/final/
export OCRX_RESULTS="$PWD/results/final"
uv run python scripts/fix_got_tokens.py results/final
uv run python scripts/audit.py results/final --samples 3 | tee results/final/audit.txt
uv run ocrx agg
uv run ocrx tex
uv run ocrx fig
cd report && tectonic -X compile main.tex && echo "report/main.pdf built"
