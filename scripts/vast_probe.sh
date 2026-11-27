#!/bin/sh
# One host health line per call, run remotely by vast_incidents.sh; keys are k=v so the Mac side can diff them.
cd /workspace/lab-ocr
q=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits | tr -d ' ')
echo "gpu=$q"
for f in results/preds/*/*.jsonl results/preds/lat/*.jsonl; do [ -f "$f" ] && printf 'n:%s=%s ' "${f#results/preds/}" "$(wc -l <"$f")"; done
echo
echo "err=$(rg -c '"status": "error"' results/preds/dmg results/preds/cln 2>/dev/null | tr '\n' ' ')"
echo "sess=$(tmux ls -F '#S' 2>/dev/null | sort | tr '\n' ',')"
echo "marks=$(cat results/run.log results/got.log results/ocr2.log 2>/dev/null | rg -o 'all done|got done|rerun done' | sort -u | tr '\n' ',')"
echo "fail=$(cat results/run.log results/got.log results/ocr2.log 2>/dev/null | rg -c '^!!!|OutOfMemoryError|Killed|Segmentation|CUDA error|Traceback')"
echo "xid=$(dmesg 2>/dev/null | rg -c 'NVRM: Xid' || echo na)"
echo "disk=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) ram=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) up=$(cut -d. -f1 /proc/uptime)"
