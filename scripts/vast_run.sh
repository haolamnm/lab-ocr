#!/bin/sh
# Full GPU-host run, started by `vast.sh run`. Engines run one at a time so each gets the whole
# machine and its throughput is measured alone; batch-1 latency runs last.
set -u
export UV_NO_SYNC=1
mkdir -p results
nvidia-smi dmon -s pucm -d 5 > results/gpu.log &
dmon=$!
step() { echo "=== $* $(date '+%F %T')"; uv run ocrx "$@" || echo "!!! failed: $*"; }

for e in tess doctr easyocr got20 smolvlm qwen20vl qwen25vl; do
	step run "$e"
	step run "$e" --pass cln
done
for e in tess doctr easyocr got20 smolvlm qwen20vl qwen25vl; do step lat "$e"; done
kill "$dmon"
echo "=== all done $(date '+%F %T')"
