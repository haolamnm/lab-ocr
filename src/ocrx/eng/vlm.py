"""Vision-language engines: MLX on macOS, vLLM on CUDA, GOT-OCR 2.0 through transformers."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import cfg
from .base import Output, load_rgb


@dataclass(frozen=True, slots=True)
class VLM:
    hf: str
    mlx: str
    label: str


VLMS = {
    "smolvlm": VLM(
        "HuggingFaceTB/SmolVLM-500M-Instruct", "mlx-community/SmolVLM-500M-Instruct-bf16", "SmolVLM-500M-Instruct"
    ),
    "qwen20vl": VLM("Qwen/Qwen2-VL-2B-Instruct", "mlx-community/Qwen2-VL-2B-Instruct-4bit", "Qwen2-VL-2B-Instruct"),
    "qwen25vl": VLM(
        "Qwen/Qwen2.5-VL-3B-Instruct", "mlx-community/Qwen2.5-VL-3B-Instruct-4bit", "Qwen2.5-VL-3B-Instruct"
    ),
}


class MLX:
    batch_size = 1

    def __init__(self, name: str) -> None:
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template

        spec = VLMS[name]
        self.name = name
        self.model_id = f"{spec.label} ({spec.mlx.rsplit('-', 1)[-1]}, MLX)"
        self.model, self.proc = load(spec.mlx)
        self.prompt: Any = apply_chat_template(self.proc, self.model.config, cfg.OCR_PROMPT, num_images=1)

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        from mlx_vlm import generate

        out = []
        for p in paths:
            image: Any = [load_rgb(p, cfg.VLM_MAX_PIXELS)]  # mlx-vlm accepts PIL images; its hints say paths
            proc: Any = self.proc
            r = generate(
                self.model, proc, self.prompt, image, max_tokens=cfg.MAX_NEW_TOKENS, temperature=0.0, verbose=False
            )
            out.append(Output(r.text, r.generation_tokens))
        return out


class VLLM:
    batch_size = 750  # one generate() call per chunk; large chunks keep the scheduler full, 3 tails per split

    def __init__(self, name: str) -> None:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        spec = VLMS[name]
        self.name = name
        self.model_id = f"{spec.label} (bf16, vLLM)"
        self.llm = LLM(
            model=spec.hf,
            dtype="bfloat16",
            max_model_len=8192,
            limit_mm_per_prompt={"image": 1, "video": 0},
            enable_prefix_caching=True,
            max_num_seqs=256,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.92,
            seed=cfg.SEED,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=cfg.MAX_NEW_TOKENS)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.OCR_PROMPT}]}]
        self.prompt = AutoProcessor.from_pretrained(spec.hf).apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        reqs = [{"prompt": self.prompt, "multi_modal_data": {"image": load_rgb(p, cfg.VLM_MAX_PIXELS)}} for p in paths]
        res = self.llm.generate(reqs, self.params, use_tqdm=False)
        return [Output(r.outputs[0].text, len(r.outputs[0].token_ids)) for r in res]


class GOT:
    name = "got20"

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        repo = "stepfun-ai/GOT-OCR-2.0-hf"
        cuda = torch.cuda.is_available()
        self.dev = "cuda" if cuda else "mps"
        self.dtype = torch.bfloat16 if cuda else torch.float16
        self.batch_size = 64 if cuda else 1
        self.model_id = f"GOT-OCR-2.0 (580M, {'bf16' if cuda else 'fp16'})"
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype=self.dtype).to(self.dev).eval()
        vt = self.model.model.vision_tower
        enc = vt.forward

        def chunked(pixel_values, *a, **k):  # eager SAM attention is O(batch * 4096^2): 64 pages asked for 24 GiB
            outs = [enc(c, *a, **k) for c in pixel_values.split(8)]
            outs[0].last_hidden_state = torch.cat([o.last_hidden_state for o in outs])
            return outs[0]

        vt.forward = chunked

    def transcribe(self, paths: Sequence[Path]) -> list[Output]:
        import torch

        tok = self.proc.tokenizer
        inputs = self.proc([load_rgb(p) for p in paths], return_tensors="pt").to(self.dev)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, tokenizer=tok, stop_strings="<|im_end|>", max_new_tokens=cfg.MAX_NEW_TOKENS
            )
        gen = self.model.generation_config
        stop = {t for t in (tok.pad_token_id, tok.eos_token_id, gen.pad_token_id) if t is not None}
        stop |= set(
            gen.eos_token_id
            if isinstance(gen.eos_token_id, list)
            else [gen.eos_token_id]
            if gen.eos_token_id is not None
            else []
        )
        new = ids[:, inputs["input_ids"].shape[1] :].tolist()
        return [
            Output(
                self.proc.decode(row, skip_special_tokens=True),
                next((i for i, t in enumerate(row) if t in stop), len(row)),
            )
            for row in new
        ]
