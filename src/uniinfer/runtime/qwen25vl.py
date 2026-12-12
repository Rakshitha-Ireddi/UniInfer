"""Qwen2.5-VL: 3-D M-RoPE positions, one visual token per 28 x 28 pixels."""
from __future__ import annotations

import time

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .base import Decoded, Encoded, Prefill, VLMRunner, confidence_record

__all__ = ["DEFAULT_MODEL", "Decoded", "Encoded", "Prefill", "QwenVLRunner", "confidence_record"]

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


class QwenVLRunner(VLMRunner):
    def __init__(self, model_id: str = DEFAULT_MODEL, max_pixels: int = 1024 * 28 * 28,
                 min_pixels: int = 256 * 28 * 28, device: str = "cuda:0"):
        self.dev = torch.device(device)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.image_token_id = self.model.config.image_token_id
        self.resolution = {"max_pixels": max_pixels}

    @property
    def text_model(self):
        return self.model.model

    def processor_inputs(self, image, prompt: str):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.proc(text=[text], images=[image], return_tensors="pt").to(self.dev)

    @torch.inference_mode()
    def encode(self, image, prompt: str) -> Encoded:
        """Run the vision encoder once and build full-length embeddings and M-RoPE position ids."""
        self._sync(); t0 = time.perf_counter()
        inp = self.processor_inputs(image, prompt)
        m = self.model
        emb = m.model.embed_tokens(inp["input_ids"])
        vis = m.visual(inp["pixel_values"].type(m.visual.dtype), grid_thw=inp["image_grid_thw"])
        mask = inp["input_ids"][0] == self.image_token_id
        emb[0, mask] = vis.to(emb.dtype)
        pos, _ = m.get_rope_index(inp["input_ids"], inp["image_grid_thw"], None, None, inp["attention_mask"])
        self._sync()
        return Encoded(emb, pos, mask, vis, {"encode_s": time.perf_counter() - t0})

    def _logits(self, **inputs) -> torch.Tensor:
        return self.model(**inputs).logits[0, -1]

    def _positions(self, p: int) -> torch.Tensor:
        return torch.full((3, 1, 1), p, device=self.dev, dtype=torch.long)

    def check_equivalence(self, sample: dict) -> tuple[str, str]:
        self.model.rope_deltas = None            # generate() would reuse the previous request's value
        return super().check_equivalence(sample)
