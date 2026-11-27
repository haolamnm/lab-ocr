#!/bin/sh
# Drive the rented GPU from the Mac: vast.sh <push|setup|fetch|probe|run|tail|pull|ssh>
# Connection comes from .vast.env (git-ignored): VAST_HOST=root@ssh5.vast.ai VAST_PORT=41234
set -eu
cd "$(dirname "$0")/.."
[ -f .vast.env ] && . ./.vast.env
: "${VAST_HOST:?set VAST_HOST in .vast.env}" "${VAST_PORT:?set VAST_PORT in .vast.env}"
DIR=/workspace/lab-ocr
SSH="ssh -p $VAST_PORT -o StrictHostKeyChecking=accept-new $VAST_HOST"
remote() { $SSH "cd $DIR && export PATH=\$HOME/.local/bin:\$PATH UV_NO_SYNC=1 && $*"; }

case "${1:-}" in
push)
	$SSH "mkdir -p $DIR"
	git ls-files | rsync -az --files-from=- -e "ssh -p $VAST_PORT" . "$VAST_HOST:$DIR/"
	;;
setup)
	$SSH "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tesseract-ocr tmux rsync >/dev/null"
	$SSH 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
	remote "uv sync --frozen --no-dev && uv pip install vllm"
	remote "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; tesseract --version | head -1"
	remote "uv run python -c 'import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))'"
	;;
fetch)
	remote "uv run ocrx fetch img gt annots --split main && uv run ocrx fetch img_gt --split cln"
	;;
probe)
	for e in ${2:-tess doctr easyocr got20 smolvlm qwen20vl qwen25vl}; do remote "uv run ocrx probe $e"; done
	;;
run)
	remote "mkdir -p results && tmux new-session -d -s ocrx 'sh scripts/vast_run.sh 2>&1 | tee -a results/run.log'"
	echo "started; follow with: scripts/vast.sh tail"
	;;
tail)
	remote "tail -n 30 results/run.log; tail -n 3 results/gpu.log"
	;;
pull)
	mkdir -p results/vast
	rsync -az -e "ssh -p $VAST_PORT" "$VAST_HOST:$DIR/results/" results/vast/
	;;
ssh)
	exec $SSH
	;;
*)
	sed -n 2,3p "$0"
	exit 2
	;;
esac
