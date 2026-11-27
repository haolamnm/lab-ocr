#!/bin/sh
# Full GPU-host run (started by `vast.sh run`). Tesseract uses the CPU while the GPU engines
# run one after another; batch-1 latency runs last, alone, so timings are not contended.
set -u
export UV_NO_SYNC=1
mkdir -p results
nvidia-smi dmon -s u -d 10 > results/gpu.log &
dmon=$!
step() { echo "=== $* $(date '+%F %T')"; uv run ocrx "$@" || echo "!!! failed: $*"; }

(step run tess && step run tess --pass cln) &
cpu=$!
for e in doctr easyocr got20 smolvlm qwen20vl qwen25vl; do
	step run "$e"
	step run "$e" --pass cln
done
wait "$cpu"
for e in tess doctr easyocr got20 smolvlm qwen20vl qwen25vl; do step lat "$e"; done
kill "$dmon"
echo "=== all done $(date '+%F %T')"
