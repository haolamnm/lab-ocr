"""Kaggle T4, batch 1 per engine on 10 `lat` pages, projected to the 2,750-page run. `just t4`."""

import csv
import io
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

N = 10
RUNS = 2750
REPO = "https://raw.githubusercontent.com/haolamnm/lab-ocr/v0.4.0"
PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)
MAX_NEW, MAX_PIXELS = 2048, 1280 * 28 * 28

subprocess.run("apt-get -qq install -y tesseract-ocr > /dev/null", shell=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-U",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "easyocr",
        "python-doctr",
    ],
    check=True,
)

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image  # noqa: E402

rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(f"{REPO}/splits/lat.csv").read().decode())))[:: 100 // N]
want = {r["sample_id"]: r["category"] for r in rows}
pages: list[Path] = []
for cat in ("text", "nontext"):
    arc = hf_hub_download("kpurkayastha/OPRB", f"test/{cat}/img.tar.gz", repo_type="dataset")
    with tarfile.open(arc) as tar:
        for m in tar:
            stem = Path(m.name).stem
            if m.isfile() and want.get(stem) == cat and (f := tar.extractfile(m)):
                out = Path("pages") / Path(m.name).name
                out.parent.mkdir(exist_ok=True)
                out.write_bytes(f.read())
                pages.append(out)


def rgb(p: Path, cap: int | None = None) -> Image.Image:
    im = Image.open(p).convert("RGB")
    if cap and im.width * im.height > cap:
        s = (cap / (im.width * im.height)) ** 0.5
        im = im.resize((int(im.width * s), int(im.height * s)))
    return im


def vlm(repo: str, quant: bool):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    q = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if quant
        else None
    )
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForImageTextToText.from_pretrained(
        repo, quantization_config=q, dtype=torch.float16, device_map="cuda"
    ).eval()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)

    def run(p: Path) -> None:
        x = proc(text=[text], images=[rgb(p, MAX_PIXELS)], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False)

    return run


def got():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf")
    model = (
        AutoModelForImageTextToText.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf", dtype=torch.float16).to("cuda").eval()
    )

    def run(p: Path) -> None:
        x = proc(rgb(p), return_tensors="pt").to("cuda")
        x["pixel_values"] = x["pixel_values"].half()
        with torch.inference_mode():
            model.generate(
                **x, do_sample=False, tokenizer=proc.tokenizer, stop_strings="<|im_end|>", max_new_tokens=MAX_NEW
            )

    return run


def doctr():
    import numpy as np
    from doctr.models import ocr_predictor

    pred = ocr_predictor("db_resnet50", "crnn_vgg16_bn", pretrained=True).to("cuda")
    return lambda p: pred([np.asarray(rgb(p))])


def easy():
    import easyocr

    r = easyocr.Reader(["en"], gpu=True, verbose=False)
    return lambda p: r.readtext(str(p))


def tess():
    return lambda p: subprocess.run(["tesseract", str(p), "-", "--psm", "3"], capture_output=True, check=True)


ENGINES = {
    "tess": tess,
    "easyocr": easy,
    "doctr": doctr,
    "got20": got,
    "smolvlm": lambda: vlm("HuggingFaceTB/SmolVLM-500M-Instruct", False),
    "qwen20vl": lambda: vlm("Qwen/Qwen2-VL-2B-Instruct", True),
    "qwen25vl": lambda: vlm("Qwen/Qwen2.5-VL-3B-Instruct", True),
}

total = 0.0
for name, make in ENGINES.items():
    run = make()
    run(pages[0])
    t = time.perf_counter()
    for p in pages:
        run(p)
    spp = (time.perf_counter() - t) / len(pages)
    total += spp * RUNS
    print(
        json.dumps({"engine": name, "n": len(pages), "spp": round(spp, 3), "eta_h": round(spp * RUNS / 3600, 2)}),
        flush=True,
    )
    del run
    torch.cuda.empty_cache()
print(json.dumps({"engine": "all", "gpu": torch.cuda.get_device_name(0), "eta_h": round(total / 3600, 1)}), flush=True)
