# ADR-0013: End-to-end serving with arrivals and prefill on the same GPU

- **Status:** Accepted
- **Date:** 2026-12-26

## Context
The serving results so far (ADR-0011, Findings 21 and 23) time only the decode side: prompt caches are computed
beforehand and copied in from host memory. That measures what KV compression can do for decoding, but a user waits
for the prefill too, and the prefill (vision encoder plus a 1,000-token language-model pass) is often the larger
cost for short-answer VQA. Decode-only speedups therefore overstate end-to-end gains, by an unknown amount. It also
hides the difference between operators: SnapKV shrinks decode memory but runs the full prefill, while visual-token
pruning before the prefill makes the prefill itself cheaper.

## Decision
1. **`serve_online`** (`uniinfer.runtime.serving`): requests carry an arrival time and a `prefill` callable. The
   loop prefills each admitted request on the same GPU, writes its compressed cache into the shared `KVPool`, and
   decodes everyone in packed steps as before. The decode-step code is shared with `serve`.
2. **Scheduling:** first come first served, prefill first, no chunked prefill. Before each decode step, every
   arrived request that fits is prefilled (`max_prefills` caps this per step). This is the simplest common
   scheduler, and it makes the prefill/decode interference visible instead of hiding it.
3. **Admission needs the compressed length before the prefill.** Every operator's budget is a function of the
   prompt length, so the job announces `kv_len`; the loop checks it against the real cache and fails on a mismatch.
   The prefill's full-length cache lives outside the pool and is freed right after compression.
4. **Metrics per request:** arrival, prefill start, first token, finish. From these: TTFT, TPOT, end-to-end latency.
   Raw per-request timings are committed, so a latency target (SLO) is chosen in the analysis, not baked into a run.
5. **Load:** all requests at once (capacity), then Poisson arrivals (`poisson_arrivals`) at multiples of the
   uncompressed capacity, with the same arrival times for every configuration.
6. **Gates:** CPU, float32: online answers equal batch-1 answers exactly, with staggered arrivals and a pool small
   enough to queue. GPU: at least 95% equal to `runner.decode` answers per configuration (`online.py --check`).

## Alternatives considered
- **Chunked prefill** (mixing prefill chunks into decode steps, as in vLLM V1 and Sarathi): better tail TPOT, but a
  different attention path for the chunks. Left for the vLLM integration.
- **Simulating prefill time** from the decode-only runs: cheap, but it would assume the answer to the question
  (how much prefill and decode interfere).
- **Disaggregated prefill/decode on two GPUs:** the decode-only runs already approximate the decode side of that.

## Consequences
- Configurations are compared on capacity and on the highest Poisson rate whose requests meet the latency target,
  which is what a deployment pays for.
- Prefill-first scheduling favours TTFT over TPOT under load; a chunked scheduler would trade differently.
- Timings are wall-clock on a shared GPU, so runs are noisy; configurations are interleaved by load level.
