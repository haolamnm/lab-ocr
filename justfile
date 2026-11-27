engines := "tess easyocr doctr got20 smolvlm qwen20vl qwen25vl"

default:
    @just --list

# install dependencies
setup:
    uv sync

# tests, lint, format, types; no GPU or network
check:
    uv run pytest -q
    uv run ruff check
    uv run ruff format --check
    uv run ty check
    ! rg -n --hidden -g '!uv.lock' -g '!.git' '^\s*(#|//|<!--)\s*[-=#*~_]{4,}' .

# OPRB test pages, GT, occluded annotations; clean originals for the cln split
fetch:
    uv run ocrx fetch img gt annots --split main
    uv run ocrx fetch img_gt --split cln

# regenerate splits/*.csv (deterministic)
split:
    uv run ocrx split

# one engine; pass = dmg (main split) or cln (clean originals)
run engine pass="dmg":
    uv run ocrx run {{engine}} --pass {{pass}}

# batch-1 latency on splits/lat.csv
lat engine:
    uv run ocrx lat {{engine}}

# every engine, every pass
all:
    for e in {{engines}}; do uv run ocrx run $e && uv run ocrx run $e --pass cln && uv run ocrx lat $e; done

# recompute all metrics into results/tables
agg:
    uv run ocrx agg

# rented GPU: just vast <push|setup|fetch|probe|run|tail|pull|ssh>
vast *args:
    sh scripts/vast.sh {{args}}

# metrics for the pulled GPU run
agg-vast:
    OCRX_RESULTS=results/vast uv run ocrx agg

t4:
    kaggle kernels push -p scripts/kaggle --accelerator NvidiaTeslaT4

t4-log:
    kaggle kernels status haolamnm/ocrx-t4eta
    kaggle kernels output haolamnm/ocrx-t4eta -p results/t4 -o -q && rg '"eta_h"' results/t4/*.log
