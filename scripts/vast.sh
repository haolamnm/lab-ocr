#!/bin/sh
# Drive the rented GPU from the Mac: vast.sh <up|push|setup|lite|fetch|prof|run [engines]|tail|stat|pull|watch|down|x CMD|ssh>
# `up` rents and writes $VAST_ENV (default .vast.env, git-ignored); every other command reads it.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
up) exec uv run python scripts/vast_up.py ;;
esac
ENV=${VAST_ENV:-.vast.env}
[ -f "$ENV" ] && . "./$ENV"
: "${VAST_HOST:?set VAST_HOST in $ENV}" "${VAST_PORT:?set VAST_PORT in $ENV}"
DIR=/workspace/lab-ocr
KEY="${VAST_KEY:-$HOME/.ssh/id_ed25519}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o ConnectTimeout=15 -p $VAST_PORT -o StrictHostKeyChecking=accept-new $VAST_HOST"
remote() { $SSH "cd $DIR && export PATH=\$HOME/.local/bin:\$PATH UV_NO_SYNC=1 HF_HUB_DISABLE_XET=1 TORCHINDUCTOR_COMPILE_THREADS=1 && $*"; }

case "${1:-}" in
push)
	$SSH "mkdir -p $DIR"
	git ls-files | rsync -az --files-from=- -e "ssh -i $KEY -o IdentitiesOnly=yes -p $VAST_PORT" . "$VAST_HOST:$DIR/"
	;;
setup)
	$SSH "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tesseract-ocr tmux rsync curl gcc python3-dev ripgrep libgl1 libglib2.0-0 >/dev/null"
	$SSH 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
	remote "uv sync --frozen --no-dev && uv pip install vllm py-spy"
	remote "nohup sh -c 'for r in Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2-VL-2B-Instruct HuggingFaceTB/SmolVLM-500M-Instruct stepfun-ai/GOT-OCR-2.0-hf; do uv run hf download \$r >/dev/null; done' > /tmp/prefetch.log 2>&1 &"
	remote "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; tesseract --version | head -1"
	remote "uv run python -c 'import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))'"
	;;
lite)
	$SSH "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux rsync curl ripgrep libgl1 libglib2.0-0 >/dev/null"
	$SSH 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
	remote "uv sync --frozen --no-dev && (uv run hf download stepfun-ai/GOT-OCR-2.0-hf >/dev/null &) && uv run ocrx fetch img --split main && uv run ocrx fetch img_gt --split cln && wait"
	;;
fetch)
	remote "uv run ocrx fetch img gt annots --split main && uv run ocrx fetch img_gt --split cln"
	;;
prof)
	for e in ${2:-tess doctr easyocr got20 smolvlm qwen20vl qwen25vl}; do
		remote "mkdir -p results/prof; nvidia-smi dmon -s pucm -d 1 > results/prof/$e.dmon & d=\$!; .venv/bin/py-spy record --subprocesses --idle -r 50 -o results/prof/$e.svg -- .venv/bin/ocrx probe $e; kill \$d"
	done
	;;
run)
	shift
	remote "mkdir -p results && tmux new-session -d -s ocrx 'sh scripts/vast_run.sh $* 2>&1 | tee -a results/run.log'"
	echo "started; follow with: scripts/vast.sh tail"
	;;
tail)
	remote "tail -n 30 results/run.log; tail -n 3 results/gpu.log"
	;;
stat)
	remote "for f in results/preds/*/*.jsonl; do echo \"\$f \$(wc -l < \$f) rows \$(rg -c '\\\"status\\\": \\\"error' \$f || echo 0) err\"; done; rg '^===|pages/s' results/run.log | tail -n 2; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader; uptime"
	;;
pull)
	mkdir -p results/vast
	rsync -az -e "ssh -i $KEY -o IdentitiesOnly=yes -p $VAST_PORT" "$VAST_HOST:$DIR/results/" results/vast/
	;;
watch)
	while sleep "${2:-600}"; do "$0" pull && "$0" tail | tail -n 4; done
	;;
down)
	"$0" pull || true
	vastai destroy instance "$VAST_ID" -y && rm "$ENV"
	;;
x)
	shift
	remote "$*"
	;;
ssh)
	exec $SSH
	;;
*)
	sed -n 2,3p "$0"
	exit 2
	;;
esac
