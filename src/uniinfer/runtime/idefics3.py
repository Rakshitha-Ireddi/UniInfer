"""Idefics3-style VLMs: SmolVLM2 (Llama-architecture SmolLM2) and Idefics3 (Llama 3).

A SigLIP encoder runs on image tiles plus a downscaled full view, a pixel-shuffle connector maps them to a fixed
number of tokens per tile, and the language model uses ordinary 1-D RoPE.
"""
from __future__ import annotations

import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .base import Encoded, VLMRunner

SMOLVLM2 = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"


class Idefics3Runner(VLMRunner):
    def __init__(self, model_id: str = SMOLVLM2, device: str = "cuda:0"):
        self.dev = torch.device(device)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.image_token_id = self.model.config.image_token_id
        self.resolution = {"longest_edge": self.proc.image_processor.size["longest_edge"]}

    @property
    def text_model(self):
        return self.model.model.text_model

    def processor_inputs(self, image, prompt: str):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[[image]], return_tensors="pt").to(self.dev)
        inp["pixel_values"] = inp["pixel_values"].to(self.model.dtype)
        return inp

    def _image_features(self, inp) -> torch.Tensor:
        """(n_vis, d) connector outputs in sequence order (the image branch of the HF forward, for one request)."""
        m = self.model.model
        px, mask, P = inp["pixel_values"][0], inp["pixel_attention_mask"][0], m.config.vision_config.patch_size
        patches = mask.unfold(1, P, P).unfold(2, P, P).sum(dim=(-1, -2)) > 0
        h = m.vision_model(pixel_values=px, patch_attention_mask=patches).last_hidden_state
        return m.connector(h).flatten(0, 1)

    @torch.inference_mode()
    def encode(self, image, prompt: str) -> Encoded:
        self._sync(); t0 = time.perf_counter()
        inp = self.processor_inputs(image, prompt)
        emb = self.text_model.get_input_embeddings()(inp["input_ids"])
        vis = self._image_features(inp)
        mask = inp["input_ids"][0] == self.image_token_id
        emb[0, mask] = vis.to(emb.dtype)
        pos = torch.arange(emb.shape[1], device=self.dev)[None]
        self._sync()
        return Encoded(emb, pos, mask, vis, {"encode_s": time.perf_counter() - t0})

    def _logits(self, **inputs) -> torch.Tensor:
        # the language model directly: the VLM forward refuses inputs_embeds without input_ids
        return self.model.lm_head(self.text_model(**inputs).last_hidden_state[:, -1:])[0, -1]

    def _positions(self, p: int) -> torch.Tensor:
        return torch.full((1, 1), p, device=self.dev, dtype=torch.long)
