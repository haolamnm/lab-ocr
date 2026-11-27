"""Qwen2-VL box collapse: starter vs plain prompt, transformers bf16 on MPS. uv run python scripts/boxab.py PAGE..."""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from ocrx import cfg
from ocrx.eng.base import load_rgb

repo = "Qwen/Qwen2-VL-2B-Instruct"
proc = AutoProcessor.from_pretrained(repo)
m = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16).to("mps").eval()
prompts = {"starter": cfg.OCR_PROMPT, "plain": "Read all the text in the image."}
for p in sys.argv[1:]:
    im = load_rgb(Path(p), cfg.VLM_MAX_PIXELS)
    for k, q in prompts.items():
        t = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True
        )
        x = proc(text=[t], images=[im], return_tensors="pt").to("mps")
        with torch.inference_mode():
            ids = m.generate(**x, max_new_tokens=60, do_sample=False)
        print(k, repr(proc.decode(ids[0, x["input_ids"].shape[1] :], skip_special_tokens=True)[:110]), flush=True)
