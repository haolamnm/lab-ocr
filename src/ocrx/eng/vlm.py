"""Vision-language engines. Same prompt, image budget and token cap everywhere (config.py).

mlx: Apple Silicon, one page at a time (the Mac run).
vllm: CUDA, offline continuous batching (the rented GPU run).
GOT-OCR2: transformers, batched generate (no prompt; it is an OCR-only model).
"""

from typing import Any

from .. import cfg
from .base import Engine, Output, load_rgb

VLMS = {  # name: (HF repo for vLLM, MLX repo, label)
    "qwen25vl": (
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
        "Qwen2.5-VL-3B-Instruct",
    ),
    "qwen20vl": ("Qwen/Qwen2-VL-2B-Instruct", "mlx-community/Qwen2-VL-2B-Instruct-4bit", "Qwen2-VL-2B-Instruct"),
    "smolvlm": (
        "HuggingFaceTB/SmolVLM-500M-Instruct",
        "mlx-community/SmolVLM-500M-Instruct-bf16",
        "SmolVLM-500M-Instruct",
    ),
}


class MLXVLM(Engine):
    def __init__(self, name):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template

        _, repo, label = VLMS[name]
        self.name, self.model_id = name, f"{label} ({repo.rsplit('-', 1)[-1]}, MLX)"
        self.model, self.proc = load(repo)
        self.proc: Any
        self.prompt: Any = apply_chat_template(self.proc, self.model.config, cfg.OCR_PROMPT, num_images=1)

    def transcribe(self, paths):
        from mlx_vlm import generate

        out = []
        for p in paths:
            image: Any = [load_rgb(p, cfg.VLM_MAX_PIXELS)]  # mlx-vlm accepts PIL images; its hints say paths only
            r = generate(
                self.model,
                self.proc,
                self.prompt,
                image,
                max_tokens=cfg.MAX_NEW_TOKENS,
                temperature=0.0,
                verbose=False,
            )
            out.append(Output(r.text, r.generation_tokens))
        return out


class VLLMVLM(Engine):
    batch_size = 256  # vLLM schedules internally; this is only the chunk size for resumable writes

    def __init__(self, name):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        repo, _, label = VLMS[name]
        self.name, self.model_id = name, f"{label} (bf16, vLLM)"
        self.llm = LLM(
            model=repo,
            dtype="bfloat16",
            max_model_len=8192,
            limit_mm_per_prompt={"image": 1},
            enable_prefix_caching=True,
            seed=cfg.SEED,
        )
        self.sp = SamplingParams(temperature=0.0, max_tokens=cfg.MAX_NEW_TOKENS)
        proc = AutoProcessor.from_pretrained(repo)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.OCR_PROMPT}]}]
        self.prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def transcribe(self, paths):
        reqs = [{"prompt": self.prompt, "multi_modal_data": {"image": load_rgb(p, cfg.VLM_MAX_PIXELS)}} for p in paths]
        res = self.llm.generate(reqs, self.sp, use_tqdm=False)
        return [Output(r.outputs[0].text, len(r.outputs[0].token_ids)) for r in res]


class GOT(Engine):
    name = "got20"

    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        repo = "stepfun-ai/GOT-OCR-2.0-hf"
        self.dev = "cuda" if torch.cuda.is_available() else "mps"
        self.dtype = torch.bfloat16 if self.dev == "cuda" else torch.float16
        self.batch_size = 16 if self.dev == "cuda" else 1
        self.model_id = f"GOT-OCR-2.0 (580M, {'bf16' if self.dev == 'cuda' else 'fp16'})"
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype=self.dtype).to(self.dev).eval()

    def transcribe(self, paths):
        import torch

        inputs = self.proc([load_rgb(p) for p in paths], return_tensors="pt").to(self.dev)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs,
                do_sample=False,
                tokenizer=self.proc.tokenizer,
                stop_strings="<|im_end|>",
                max_new_tokens=cfg.MAX_NEW_TOKENS,
            )
        new = ids[:, inputs["input_ids"].shape[1] :]
        tok = self.proc.tokenizer
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        return [Output(self.proc.decode(row, skip_special_tokens=True), int((row != pad).sum())) for row in new]
