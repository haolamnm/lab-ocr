"""Run one model over the 1,000-page sample. Resumable: results/preds/<model>.jsonl.

uv run python src/run.py <model> [--limit N]
"""

import argparse
import csv
import json
import os
import subprocess
import time

from PIL import Image

from common import RESULTS, ROOT, SAMPLE_CSV, compute_metrics, read_gt_tokens

OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)
MAX_NEW_TOKENS = 2048
VLM_MAX_PIXELS = 1280 * 28 * 28  # same budget as the starter notebook


def load_rgb(path, max_pixels=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
    if max_pixels and im.width * im.height > max_pixels:
        s = (max_pixels / (im.width * im.height)) ** 0.5
        im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    return im


def reading_order(boxes):
    """boxes: list of (x0, y0, x1, y1, text). Group into lines by vertical overlap, then left to right."""
    boxes = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    lines, cur = [], []
    for b in boxes:
        if cur:
            cy = sum((c[1] + c[3]) / 2 for c in cur) / len(cur)
            h = sum(c[3] - c[1] for c in cur) / len(cur)
            if abs((b[1] + b[3]) / 2 - cy) > 0.5 * h:
                lines.append(cur)
                cur = []
        cur.append(b)
    if cur:
        lines.append(cur)
    return "\n".join(" ".join(b[4] for b in sorted(line, key=lambda b: b[0])) for line in lines)


# ---------------------------------------------------------------- backends
class Tesseract:
    model_id = "Tesseract 5 (LSTM, eng, psm 3)"

    def __call__(self, path):
        out = subprocess.run(
            ["tesseract", str(path), "-", "-l", "eng", "--psm", "3"], capture_output=True, text=True, check=True
        )
        return out.stdout, None


class EasyOCR:
    model_id = "EasyOCR (CRAFT + CRNN, en)"

    def __init__(self):
        import easyocr

        self.r = easyocr.Reader(["en"], gpu="mps", verbose=False)

    def __call__(self, path):
        res = self.r.readtext(str(path))
        boxes = [
            (min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q), t)
            for q, t, _ in res
        ]
        return reading_order(boxes), None


class DocTR:
    model_id = "docTR (db_resnet50 + crnn_vgg16_bn)"

    def __init__(self):
        import torch
        from doctr.models import ocr_predictor

        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.p = ocr_predictor("db_resnet50", "crnn_vgg16_bn", pretrained=True).to(self.dev)

    def __call__(self, path):
        import numpy as np
        import torch

        with torch.inference_mode():
            doc = self.p([np.asarray(load_rgb(path))])
        return doc.render(), None


class MLXVLM:
    def __init__(self, repo, label):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template

        self.model_id = label
        self.model, self.proc = load(repo)
        self.prompt = apply_chat_template(self.proc, self.model.config, OCR_PROMPT, num_images=1)

    def __call__(self, path):
        from mlx_vlm import generate

        im = load_rgb(path, VLM_MAX_PIXELS)
        r = generate(
            self.model, self.proc, self.prompt, [im], max_tokens=MAX_NEW_TOKENS, temperature=0.0, verbose=False
        )
        return r.text, r.generation_tokens


class GOT:
    model_id = "GOT-OCR-2.0 (580M, fp16)"

    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        repo = "stepfun-ai/GOT-OCR-2.0-hf"
        self.dev = "mps"
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.float16).to(self.dev).eval()

    def __call__(self, path):
        import torch

        inputs = self.proc(load_rgb(path), return_tensors="pt").to(self.dev)
        inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs,
                do_sample=False,
                tokenizer=self.proc.tokenizer,
                stop_strings="<|im_end|>",
                max_new_tokens=MAX_NEW_TOKENS,
            )
        new = ids[0, inputs["input_ids"].shape[1] :]
        return self.proc.decode(new, skip_special_tokens=True), int(new.numel())


MODELS = {
    "tesseract": Tesseract,
    "easyocr": EasyOCR,
    "doctr": DocTR,
    "got_ocr2": GOT,
    "qwen25vl_3b": lambda: MLXVLM("mlx-community/Qwen2.5-VL-3B-Instruct-4bit", "Qwen2.5-VL-3B-Instruct (4-bit)"),
    "qwen2vl_2b": lambda: MLXVLM("mlx-community/Qwen2-VL-2B-Instruct-4bit", "Qwen2-VL-2B-Instruct (4-bit)"),
    "smolvlm_500m": lambda: MLXVLM("mlx-community/SmolVLM-500M-Instruct-bf16", "SmolVLM-500M-Instruct (bf16)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    with open(SAMPLE_CSV) as f:
        pairs = list(csv.DictReader(f))[: a.limit]
    out = RESULTS / "preds" / f"{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["sample_id"] for l in out.open() if l.strip()}
    todo = [p for p in pairs if p["sample_id"] not in done]
    print(f"{a.model}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    m = MODELS[a.model]()
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    with out.open("a") as f:
        for i, p in enumerate(todo, 1):
            row = dict(p, model=a.model, model_id=m.model_id)
            gt = " ".join(read_gt_tokens(ROOT / p["gt_path"]))
            try:
                t = time.perf_counter()
                pred, ntok = m(ROOT / p["image_path"])
                row.update(
                    status="ok",
                    latency_sec=time.perf_counter() - t,
                    prediction=pred,
                    generated_tokens=ntok,
                    possibly_truncated=bool(ntok and ntok >= MAX_NEW_TOKENS),
                    ground_truth=gt,
                    **compute_metrics(gt, pred),
                )
            except Exception as e:  # keep going, record the failure
                row.update(status="error", error=repr(e))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} last={row.get('latency_sec', 0):.1f}s cer={row.get('cer', -1):.3f}", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
