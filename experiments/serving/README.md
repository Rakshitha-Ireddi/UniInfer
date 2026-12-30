# Experiment: throughput under a fixed KV-memory cap (v0.3)

**Question.** Earlier results charge each request an average share of KV memory. Does that saving turn into
throughput when many requests share one KV pool, and do per-request policies still win when a retry has to pay
for the memory and the decode steps it really uses?

**Method** ([ADR-0011](../../docs/adr/0011-packed-decode-kv-pool.md)). All requests decode together inside one
fixed pool of KV slots (`uniinfer.runtime.serving`). Each owns exactly the slots it needs, so different KV
budgets fit side by side without padding. Requests are admitted first come, first served, as slots free up.

- **Requests:** the 300 held-out ones of the [escalation run](../escalation/README.md), each sent twice, all
  waiting at time 0.
- **Policies:** fixed earlier on the v0.2 requests. Nothing is tuned here.
- **Timed:** the decode side only (admission, copy from host memory, batched decode). Encode and prefill are done
  beforehand, as in a disaggregated deployment.
- **Two loads:** natural short answers, and 64 tokens per request (generation continues past the answer; the
  score uses the answer only).

| Step | Command | Needs |
|---|---|---|
| 1 | `python experiments/serving/run.py --check` | GPU; must print `SERVING PASS` |
| 2 | `python experiments/serving/run.py --copies 2` | GPU, about 1 h |
| 3 | `python experiments/serving/analyze.py > results/v0.3-serving/serving_analysis.txt` | CPU |
| 4 | `python experiments/serving/figures.py` | CPU |
| 5 | `python experiments/serving/models.py --model M` for each model (`--check` first) | GPU, 20 min to 2 h per model |
| 6 | `python experiments/serving/analyze_models.py > results/v0.3-serving-models/serving_models_analysis.txt`, then `figures_models.py` | CPU |

## Results

RTX A5000, median of 3 repeats in random order.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/serving_dark.png">
  <img alt="Answer score vs requests per second for SnapKV ratios, per-task ratios and cascades in a 144 MB KV pool" src="../../docs/figures/serving_light.png">
</picture>

**Correctness.** Batched answers equal batch-1 answers on 98.7–99.0% of 300 requests, and scores differ by at most
0.002. On CPU in float32 they match exactly (`tests/test_serving.py`).

### 1. KV compression multiplies decode throughput

144 MB pool (4096 tokens):

| KV kept | Score | Requests/s, 64 tokens each | Requests/s, short answers |
|---|:-:|:-:|:-:|
| 100% | 0.891 | 2.0 | 35 |
| 25% | 0.885 | 7.1 (3.6x) | 137 (4.0x) |
| **15%** | 0.88 | **10.3 (5.1x)** | **218 (6.3x)** |
| 10% | 0.857 | 13.1 (6.5x) | 292 (8.4x) |
| 5% | 0.75 | 17.8 (8.9x) | 368 (10.6x) |

With twice the pool the gain at 15% is 4.2x and 4.5x.

### 2. Confidence cascades mostly do not pay off under load

Each cascade is compared with the best *simpler* choice that is at least as fast: one ratio for everyone, a ratio
per task, or a mix of two such policies. Score difference with 95% CI:

| Cascade | Short answers, 144 MB | Short, 288 MB | 64 tokens, 144 MB | 64 tokens, 288 MB |
|---|:-:|:-:|:-:|:-:|
| 7.5% plan | −0.005 [−0.021, +0.009] | −0.008 [−0.024, +0.008] | +0.002 [−0.014, +0.018] | −0.002 [−0.019, +0.013] |
| 5% plan | −0.066 [−0.094, −0.038] | −0.077 [−0.107, −0.048] | −0.056 [−0.084, −0.030] | −0.061 [−0.090, −0.035] |
| 7.5% plan, early stop | +0.003 [−0.014, +0.020] | +0.002 [−0.016, +0.019] | +0.017 [−0.000, +0.035] | +0.010 [−0.009, +0.029] |
| 5% plan, early stop | −0.051 [−0.079, −0.024] | −0.056 [−0.085, −0.029] | **+0.055 [+0.030, +0.083]** | **+0.024 [+0.004, +0.046]** |

- The plain cascade ties or loses everywhere. The "memory freed before the retry" cost model (ADR-0008) counts
  the largest cache a request holds, but a retry occupies the pool and the GPU a second time.
- **Early stop** abandons an attempt as soon as one answer token falls below the threshold, because the retry is
  then certain. It gives the same answers for less work, and speeds the cascades up by 17–41%.
- Even so, on real short answers the cascade only ties (7.5%) or loses (5%). It wins only in the 64-token load at
  the 5% plan. That load is the best case for early stop: the answer comes first, so a doomed attempt is dropped
  within a few tokens.

**What this corrects.** The escalation study's gains over static SnapKV hold for *peak memory per request*, not for
throughput. For serving, pick one SnapKV ratio around 10–15%, or one per task.

## Three models in the same KV memory

Does the throughput gain depend on the model? Same harness, one **1 GB** pool for every model, single SnapKV ratios,
150 held-out requests (50 per task) each sent 4 times, 3 repeats ([`models.py`](models.py),
[`analyze_models.py`](analyze_models.py)). Each model passed the batched-equals-batch-1 gate first (97–100%).

| | KV per token | Uncompressed prompt | Fastest ratio within 2 points | Speedup, 64 tokens | Speedup, short answers | Score change |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B | 36 KB | 28 MB | 25% | 3.0x | 2.7x | −0.003 [−0.028, +0.022] |
| SmolVLM2-2.2B | 192 KB | 232 MB | 25% | 3.9x | 4.6x | −0.018 [−0.040, +0.002] |
| **Idefics3-8B** | 128 KB | 324 MB | **5%** | **13.7x** | **20.4x** | +0.003 [−0.007, +0.019] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/serving_models_dark.png">
  <img alt="Score vs requests per second for three models at SnapKV ratios from 100% to 3% in a 1 GB KV pool" src="../../docs/figures/serving_models_light.png">
</picture>

- **How far a model's KV can be cut sets the gain.** Idefics3 keeps its score down to 5% KV, so the same pool holds
  20x more requests. Qwen's cliff stops it at about 25% for a 2-point tolerance.
- **The cheapest cache is not the best one to compress.** Qwen stores 4–5x less KV per token (2 KV heads), so
  uncompressed it serves the most. Idefics3 at 5% still decodes only 10 requests/s with 64 tokens each (an 8B model),
  against 15 for Qwen at 25%: what compression buys depends on how much of the pool each request used to fill.
- Scores include MMBench, whose answers cannot change under the default protocol
  ([`experiments/models/`](../models/README.md)), for every model alike.

## What survives end to end: a prediction

The runs above time the decode side. Every sweep also timed each request's encode (processor and vision encoder) and
language-model prefill at batch 1 on the same GPU. [`bound.py`](bound.py) adds them to the measured decode cost per
request, assuming one GPU and perfectly batched decode, to predict end-to-end capacity
([`bound.txt`](../../results/v0.3-serving-models/bound.txt), figure from [`figures_bound.py`](figures_bound.py)):

| Model (SnapKV ratio) | Encode | Prefill | Decode, 64 tokens | Decode-only | **End to end** | Encoder off the GPU path |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B (25%) | 0.39 s | 0.10 s | 0.20 → 0.07 s | 3.0x | **1.24x** | 1.78x |
| SmolVLM2-2.2B (25%) | 0.35 s | 0.08 s | 0.41 → 0.10 s | 3.9x | **1.57x** | 2.63x |
| Idefics3-8B (5%) | 0.34 s | 0.51 s | 1.31 → 0.10 s | 13.7x | **2.29x** | 3.02x |

With short answers the same three give 1.02x, 1.12x and 1.15x end to end (1.09x, 1.52x, 1.26x with the encoder off
the GPU path): decoding a few tokens is already cheap, and the encoder and prefill are what remain.

On Qwen, visual-token pruning to 50% (redundancy pruning, `dissim`; Qwen is the one model with a visual sweep) cuts the prefill from
0.10 to 0.06 s and the KV to 52%. Predicted: 1.21x end to end with 64 tokens and **1.10x with short answers, against
1.02x for SnapKV**; with the encoder moved off the GPU path, 1.61x against 1.09x. Combined with SnapKV it reaches 1.38x
(64 tokens). Decode rates at its KV are interpolated between measured ratios.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/serving_bound_dark.png">
  <img alt="Decode-only speedup measured vs predicted end-to-end speedup for three models, 64-token and short answers" src="../../docs/figures/serving_bound_light.png">
</picture>

- **The vision encoder sets the ceiling.** It takes 0.34–0.39 s per request on all three models, more than the
  prefill on Qwen and SmolVLM2, and no operator in this repo makes it cheaper. Encoder-side token reduction or
  caching is the next lever, not a smaller KV cache.
- **This is a bound, not a measurement.** SnapKV's own scoring time is not counted, which favours compression. Prefill
  is timed at batch 1; batched prefill would be cheaper and would raise every predicted speedup a little. The timings come from the sweeps (450 requests), the decode rates from
  the serving runs (150 others). [`online.py`](online.py) measures the real thing (ADR-0013); its GPU runs are pending.

## Read before citing

- **Decode only.** Encode + prefill takes 0.50 s per request here, about 2 requests/s per GPU. With short answers,
  one GPU doing both is limited by prefill and gains nothing. The decode gains matter with separate prefill
  machines, long outputs, or tight KV memory.
- **Early stop was added after the first run** had shown the plain cascade losing. That run is kept in
  `results/v0.3-serving/first_run/` (one copy per request, also a 576 MB pool; some timings there were disturbed).
- CIs cover the choice of requests, not timing noise, and 16 comparisons are shown uncorrected.
- SnapKV ratios between 5% and 7% were not run; a 6% setting could narrow the cascade's win in the 64-token load.
- The three-model runs keep caches in ordinary host memory (Idefics3's are large), so their copies are slower
  than in the Qwen-only runs above. Encode + prefill took 0.9 s (Qwen), 1.1 s (SmolVLM2) and 1.9 s (Idefics3).
- Attention scans the whole used part of the pool. A paged-attention kernel would change absolute speeds.
