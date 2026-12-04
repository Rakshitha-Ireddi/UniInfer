# ADR-0011: Batched decode with per-request KV lengths in one shared pool

- **Status:** Accepted
- **Date:** 2026-12-04

## Context
Per-request KV budgets only help when requests share KV memory. Padding every cache to the longest one in the
batch gives that memory back, and a paged-attention kernel (vLLM) is a large dependency to change for research.

## Decision
1. **One fixed pool of KV slots** (`KVPool`). A request owns exactly the slots it needs, in any order. Cached keys
   already carry their rotary position, so slot order does not matter.
2. **Packed decode.** One step feeds one new token per request as a single sequence. A 4-D attention mask hides
   other requests' slots. This runs on the unmodified SDPA model.
3. **Admission control.** A request enters when its prompt KV plus its maximum output fit, so the cap is never
   exceeded. Cascade retries go to the front of the queue.
4. **Early stop.** The retry rule is on the minimum token log-prob, so an attempt ends at the first answer token
   below the threshold. Answers are unchanged.
5. **Gates.** Exact equality with batch-1 decoding on CPU (float32, recycled slots filled with garbage); at least
   95% identical answers on the GPU, where batching changes bf16 rounding.

## Alternatives considered
- **Left-padding:** simplest, but memory is batch size × longest cache.
- **vLLM:** the right production target, still on the roadmap. It needs compressed prompts as a block type.

## Consequences
- Throughput under a cap is measured instead of inferred from average KV cost. This showed that the "max" cost
  model of ADR-0008 and ADR-0010 describes peak memory, not throughput.
- Attention cost grows with batch size × used slots. That is fine for small pools, and too slow for very large ones.
- Every layer must keep the same number of tokens, so PyramidKV caches are not supported.
