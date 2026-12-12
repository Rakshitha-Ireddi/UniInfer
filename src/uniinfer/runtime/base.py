"""Model-independent VLM runtime with explicit control over visual tokens and the KV cache.

We bypass `generate()` and run prefill/decode ourselves so that we can
  1. drop visual tokens while keeping each survivor's original position id, and
  2. swap in a compressed KV cache after prefill.
With no compression, the output is token-identical to HF `generate()` (greedy); `check_equivalence`
verifies this for every model. ADR-0003 explains the design, ADR-0012 the split into one class per model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import torch
from transformers.cache_utils import DynamicCache

from ..compression import (
    WindowQueryCapture,
    compress_kv_l2norm,
    compress_kv_pyramid,
    compress_kv_snapkv,
    kv_tokens,
    select_visual_tokens,
    visual_attention_scores,
    window_attention,
)
from ..data import MAX_NEW_TOKENS
from ..metrics import SCORERS
from ..signals import answer_confidence, token_confidence


@dataclass
class Prefill:
    first_token: int
    first_conf: dict          # token_confidence() of the first generated token
    cache: DynamicCache
    seq_len: int
    seconds: float
    queries: dict | None = None  # observation-window queries per layer (attention-guided methods only)


@dataclass
class Decoded:
    text: str
    n_tokens: int
    seconds: float
    token_logprobs: list      # log-prob of each greedy token, first token included


def confidence_record(pre: Prefill, dec: Decoded) -> dict:
    """Flat confidence fields stored per (request, config) in sweep results."""
    rec = {f"first_{k}": round(v, 6) for k, v in pre.first_conf.items()}
    rec.update({f"ans_{k}": round(v, 6) for k, v in answer_confidence(dec.token_logprobs).items()})
    return rec


@dataclass
class Encoded:
    embeds: torch.Tensor      # (1, L, d) text and visual embeddings
    position_ids: torch.Tensor  # (..., L); Qwen2.5-VL: (3, 1, L) M-RoPE ids, others: (1, L)
    image_mask: torch.Tensor  # (L,) bool
    visual: torch.Tensor      # (n_vis, d)
    timings: dict = field(default_factory=dict)

    @property
    def next_position(self) -> int:
        return int(self.position_ids.max()) + 1


class VLMRunner:
    """Stages shared by every model. A subclass loads the model and says how to encode an image and prompt
    (`processor_inputs`, `encode`) and how to call its language model (`text_model`, `_logits`, `_positions`)."""

    model: torch.nn.Module
    dev: torch.device
    eos: set
    resolution: dict          # image-size setting, stored in the sweep's metadata

    # ------------------------------------------------------------------ model-specific
    @property
    def text_model(self) -> torch.nn.Module:
        """The module that owns the decoder `layers`."""
        raise NotImplementedError

    def processor_inputs(self, image, prompt: str):
        raise NotImplementedError

    def encode(self, image, prompt: str) -> Encoded:
        raise NotImplementedError

    def _logits(self, **inputs) -> torch.Tensor:
        """Logits of the last position, (vocab,). `inputs` holds inputs_embeds or input_ids, plus the cache."""
        raise NotImplementedError

    def _positions(self, p: int) -> torch.Tensor:
        """Position ids of one new token at position p."""
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers
    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    # ------------------------------------------------------------------ stages
    @torch.inference_mode()
    def prefill(self, enc: Encoded, keep: torch.Tensor, capture: bool = False) -> Prefill:
        """Prefill on the kept tokens only; also reports first-token confidence (free: logits exist).

        capture=True also stores the observation-window queries per layer (read-only hooks; outputs are
        unchanged), which SnapKV and FastV-style scoring need.
        """
        e, p = enc.embeds[:, keep], enc.position_ids[..., keep]
        L = e.shape[1]
        self._sync(); t0 = time.perf_counter()
        cap = WindowQueryCapture(self.model) if capture else None
        if cap is not None:
            cap.__enter__()
        try:
            cache = DynamicCache()
            last = self._logits(inputs_embeds=e, position_ids=p,
                                attention_mask=torch.ones(1, L, device=self.dev, dtype=torch.long),
                                past_key_values=cache, use_cache=True)
        finally:
            if cap is not None:
                cap.__exit__(None, None, None)
        first = int(last.argmax())
        conf = token_confidence(last)
        self._sync()
        return Prefill(first, conf, cache, L, time.perf_counter() - t0,
                       cap.queries if cap is not None else None)

    @staticmethod
    def compress(pre: Prefill, kv_method: str, kv_ratio: float) -> DynamicCache:
        """New compressed cache; `pre.cache` is left untouched so several settings can share one prefill."""
        if kv_method == "l2norm" or kv_ratio >= 1.0:
            return compress_kv_l2norm(pre.cache, kv_ratio)
        if kv_method in ("snapkv", "pyramid"):
            if pre.queries is None:
                raise ValueError(f"{kv_method} needs prefill(..., capture=True)")
            fn = compress_kv_snapkv if kv_method == "snapkv" else compress_kv_pyramid
            return fn(pre.cache, pre.queries, kv_ratio)
        raise ValueError(f"unknown kv_method {kv_method!r}")

    def keep_mask(self, enc: Encoded, ratio: float, method: str, full: Prefill | None = None) -> torch.Tensor:
        """Visual keep-mask. Method 'attn' needs a captured prefill over the full sequence (`full`)."""
        scores = None
        if method == "attn" and ratio < 1.0:
            if full is None or full.queries is None:
                raise ValueError("v_method 'attn' needs a full-sequence prefill with capture=True")
            scores = visual_attention_scores(full.cache, full.queries, enc.image_mask)
        return select_visual_tokens(enc.image_mask, enc.visual, ratio, method, scores)

    @torch.inference_mode()
    def refeed_last(self, enc: Encoded, pre: Prefill, cache: DynamicCache) -> Prefill:
        """`pre` with its first token recomputed from the compressed `cache` (modified in place).

        Compression normally happens after the prefill has already produced the first token, so that token never
        depends on it: a one-letter answer cannot change at any KV ratio. Here the last prompt token is dropped
        from the cache and fed again, as when a compressed prefix is reused. Every KV method keeps the last
        positions, so the last cache slot is the last prompt token in every layer and head.
        """
        for li in range(len(cache.key_cache)):
            cache.key_cache[li] = cache.key_cache[li][:, :, :-1]
            cache.value_cache[li] = cache.value_cache[li][:, :, :-1]
        n = cache.key_cache[0].shape[-2]
        last = self._logits(inputs_embeds=enc.embeds[:, -1:], position_ids=enc.position_ids[..., -1:],
                            attention_mask=torch.ones(1, n + 1, device=self.dev, dtype=torch.long),
                            past_key_values=cache, use_cache=True)
        return replace(pre, first_token=int(last.argmax()), first_conf=token_confidence(last))

    @torch.inference_mode()
    def decode(self, pre: Prefill, cache: DynamicCache, next_position: int, max_new_tokens: int) -> Decoded:
        """Greedy decode. Decode-step positions continue from max(prompt position) + 1, as in HF.

        Records the log-prob of every greedy token (the first one comes from the prefill logits).
        """
        tok = pre.first_token
        toks, logprobs = [tok], [pre.first_conf["logprob"]]
        self._sync(); t0 = time.perf_counter()
        for t in range(max_new_tokens - 1):
            if tok in self.eos:
                break
            cur = cache.key_cache[0].shape[-2]
            step = self._logits(input_ids=torch.tensor([[tok]], device=self.dev),
                                position_ids=self._positions(next_position + t),
                                attention_mask=torch.ones(1, cur + 1, device=self.dev, dtype=torch.long),
                                past_key_values=cache, use_cache=True)
            tok = int(step.argmax())
            toks.append(tok)
            logprobs.append(torch.log_softmax(step.float(), dim=-1)[tok].item())
        self._sync()
        text = self.proc.tokenizer.decode([x for x in toks if x not in self.eos], skip_special_tokens=True)
        return Decoded(text.strip(), len(toks), time.perf_counter() - t0, logprobs)

    # ------------------------------------------------------------------ end-to-end
    @torch.inference_mode()
    def run(self, image, prompt: str, v_ratio=1.0, v_method="dissim", kv_ratio=1.0, max_new_tokens=32,
            kv_method="l2norm") -> str:
        """Answer one request under a single configuration."""
        return self.run_with_confidence(image, prompt, v_ratio, v_method, kv_ratio, max_new_tokens, kv_method)[0]

    @torch.inference_mode()
    def run_with_confidence(self, image, prompt: str, v_ratio=1.0, v_method="dissim", kv_ratio=1.0,
                            max_new_tokens=32, kv_method="l2norm") -> tuple[str, dict]:
        """Answer plus confidence signals: first_* (first token) and answer-level log-prob stats.

        v_method 'attn' first runs a full prefill to score image tokens (in deployment layers 0-2 suffice).
        """
        enc = self.encode(image, prompt)
        full = None
        if v_method == "attn" and v_ratio < 1.0:
            full = self.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
        keep = self.keep_mask(enc, v_ratio, v_method, full)
        del full
        pre = self.prefill(enc, keep, capture=kv_method in ("snapkv", "pyramid") and kv_ratio < 1.0)
        dec = self.decode(pre, self.compress(pre, kv_method, kv_ratio), enc.next_position, max_new_tokens)
        return dec.text, confidence_record(pre, dec)

    @torch.inference_mode()
    def sweep(self, sample: dict, v_ratios, v_methods, kv_ratios, kv_methods=("l2norm",),
              refeed: bool = False) -> dict:
        """Evaluate every configuration on one sample, reusing the encoder pass and the prefills.

        Config order: visual configs ("full" first); for each, KV ratio 1.0 once, then every
        (kv_method, kv_ratio < 1). With kv_methods=("l2norm",) this is exactly the v0.1/v0.2 order.
        refeed=True also reads the first token from the compressed cache (see `refeed_last`).
        """
        enc = self.encode(sample["image"], sample["prompt"])
        scorer, max_new = SCORERS[sample["dataset"]], MAX_NEW_TOKENS[sample["dataset"]]
        vconfigs = [("full", 1.0)] + [(m, r) for m in v_methods for r in v_ratios if r < 1.0]
        kconfigs = [(kv_methods[0], 1.0)] + [(km, r) for km in kv_methods for r in kv_ratios if r < 1.0]
        capture = bool({"snapkv", "pyramid"} & set(kv_methods)) or "attn" in v_methods
        results, full = [], None
        for method, vr in vconfigs:
            keep = self.keep_mask(enc, vr, "uniform" if method == "full" else method, full)
            pre = self.prefill(enc, keep, capture=capture)
            if method == "full":
                full = pre  # FastV-style scores come from the full-sequence prefill
            for km, kr in kconfigs:
                cache = self.compress(pre, km, kr)
                kv_len = kv_tokens(cache)
                p = self.refeed_last(enc, pre, cache) if refeed else pre
                dec = self.decode(p, cache, enc.next_position, max_new)
                results.append(dict(v_method=method, v_ratio=vr, kv_method=km, kv_ratio=kr, pred=dec.text,
                                    score=scorer(dec.text, sample["answers"]),
                                    n_vis_kept=int(keep[enc.image_mask].sum()), seq_len=pre.seq_len, kv_len=kv_len,
                                    prefill_s=round(pre.seconds, 4), decode_s=round(dec.seconds, 4),
                                    n_new=dec.n_tokens, **confidence_record(p, dec)))
                del cache
            if pre is not full:
                del pre
        del full
        return dict(id=sample["id"], dataset=sample["dataset"], answers=list(sample["answers"]),
                    category=sample.get("category"), n_vis=int(enc.image_mask.sum()),
                    seq_len=int(enc.image_mask.numel()), encode_s=round(enc.timings["encode_s"], 4),
                    configs=results)

    @torch.inference_mode()
    def check_attention(self, image, prompt: str) -> list[float]:
        """Per-layer relative error between the model's own attention output for the observation window and
        the one rebuilt from captured queries + cached keys/values (what SnapKV/FastV-style scoring uses).

        An error in the captured queries, RoPE, scaling, causal mask or GQA grouping shows up here. Expect
        about 1e-3 (bf16 noise).
        """
        enc = self.encode(image, prompt)
        outs: dict[int, torch.Tensor] = {}
        W = WindowQueryCapture(self.model).window

        def grab(mod, args, kwargs, output):
            outs[mod.layer_idx] = output[0][:, -W:].float()

        hooks = [layer.self_attn.register_forward_hook(grab, with_kwargs=True) for layer in self.text_model.layers]
        try:
            pre = self.prefill(enc, torch.ones_like(enc.image_mask), capture=True)
        finally:
            for h in hooks:
                h.remove()
        errs = []
        for li, layer in enumerate(self.text_model.layers):
            attn = layer.self_attn
            p = window_attention(pre.queries[li], pre.cache.key_cache[li])                  # (1, H, W, L)
            v = pre.cache.value_cache[li].float().repeat_interleave(p.shape[1] // pre.cache.value_cache[li].shape[1], 1)
            o = (p @ v).transpose(1, 2).reshape(1, W, -1)                                     # (1, W, H*D)
            o = attn.o_proj(o.to(attn.o_proj.weight.dtype)).float()
            errs.append(float((o - outs[li]).norm() / outs[li].norm()))
        return errs

    @torch.inference_mode()
    def check_equivalence(self, sample: dict) -> tuple[str, str]:
        """(HF generate output, our output) for the uncompressed configuration; they must match."""
        inp = self.processor_inputs(sample["image"], sample["prompt"])
        max_new = MAX_NEW_TOKENS[sample["dataset"]]
        g = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        ref = self.proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return ref, self.run(sample["image"], sample["prompt"], max_new_tokens=max_new)
