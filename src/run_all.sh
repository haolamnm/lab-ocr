#!/bin/sh
# Run every model serially (one at a time, so latencies are comparable) over the 1,000-page sample.
cd "$(dirname "$0")/.." || exit 1
for m in tesseract doctr easyocr qwen25vl_3b got_ocr2 qwen2vl_2b smolvlm_500m; do
  echo "=== $m $(date '+%F %T')"
  uv run python src/run.py "$m" 2>&1 | grep -E '^[a-z0-9_]+:|^loaded|^[0-9]+/|Error|Traceback'
done
echo "=== all done $(date '+%F %T')"
