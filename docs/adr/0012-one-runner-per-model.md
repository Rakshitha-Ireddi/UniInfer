# ADR-0012: One runner per model on a shared base, and a first-token protocol

- **Status:** Accepted
- **Date:** 2026-12-12

## Context
Every result up to v0.3 used Qwen2.5-VL-3B, and the runtime was written for it (3-D M-RoPE, its encoder call).
Testing whether the findings generalize needs other models behind exactly the same prefill, compression and decode.

While preparing that comparison we found a protocol problem. Compression happens after the prefill, and the prefill
already yields the first answer token. An answer that is one letter (MMBench) therefore cannot change at any KV
ratio, so MMBench's "insensitivity to KV" was true by construction.

## Decision
1. **`VLMRunner` (base) owns the stages**: prefill, compress, decode, sweep and both gates. A model subclass only
   provides loading, `encode`, position ids and the language-model call.
2. **Second and third model: SmolVLM2-2.2B and Idefics3-8B**, through one `Idefics3Runner`. Their language models
   (SmolLM2, Llama 3) and vision encoder (SigLIP) are unrelated to Qwen's, and both run on the pinned transformers.
3. **`refeed_last` / `--refeed-last`**: drop the last prompt token from the compressed cache and feed it again, so
   the first answer token also depends on the compressed cache. The default stays as before, which is what a
   single-turn server does.
4. **Comparisons name their requests** (`sweep.py --ids-from`), and `datasets` is pinned. Its streaming shuffle
   changed between versions 3.6 and 5.0, so the same seed gives different requests.

## Alternatives considered
- **LLaVA-OneVision, InternVL3:** strong models, but with Qwen language models, so a weaker test of generality.
- **Making the strict protocol the default:** it would break comparability with every published sweep, and it
  overstates the damage in single-turn serving, where the first token really is free.

## Consequences
- Adding a model is about 80 lines plus two gates (`--check`, `--check-attn`).
- Scores on one-token tasks under the default protocol must not be read as robustness to KV compression.
- `experiments/serving` and `experiments/escalation` still use Qwen2.5-VL only.
