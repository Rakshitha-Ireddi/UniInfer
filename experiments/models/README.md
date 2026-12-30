# Experiment: do the SnapKV findings hold beyond Qwen2.5-VL? (v0.3)

**Why.** Every earlier result is on Qwen2.5-VL-3B. Two of them are surprising enough to be model-specific: SnapKV's
cliff between 5% and 4% KV, and PyramidKV being much worse than SnapKV. This experiment re-runs both on two models
that share neither the language model nor the vision encoder with Qwen.

| Model | Language model | Vision | Median prompt (DocVQA + TextVQA) |
|---|---|---|:-:|
| Qwen2.5-VL-3B | Qwen2.5 | own ViT, 3-D M-RoPE | 1037 tokens |
| SmolVLM2-2.2B | SmolLM2 (Llama architecture) | SigLIP tiles, 81 tokens each | 1117 tokens |
| Idefics3-8B | Llama 3 | SigLIP tiles, 169 tokens each | 2347 tokens |

**Method.** The same 450 requests (150 each from DocVQA, TextVQA and MMBench), all visual tokens, SnapKV from 100% to
2% KV and PyramidKV at 25, 15, 10 and 5%. The questions were fixed before the sweeps finished (docstring of
[`analyze.py`](analyze.py)); the allocation check in section 4 was added later. Each model passed both gates:
output identical to HF `generate()`, and rebuilt attention equal to the model's own (worst relative error 0.0117 Qwen,
0.0025 SmolVLM2, 0.0036 Idefics3). After the runtime was split per model, Qwen still reproduces the published sweep
(780/780 answers and confidences on 60 requests).

**Scoring.** SmolVLM2 and Idefics3 end answers with a period, which DocVQA's ANLS counts as an error ("14." scores
0.67 against "14"). We strip one trailing period on DocVQA for every model. This changes uncompressed DocVQA from 0.673
to 0.798 (SmolVLM2), 0.785 to 0.853 (Idefics3) and 0.912 to 0.911 (Qwen).

## Pipeline

```bash
K=1.0,0.5,0.25,0.15,0.1,0.09,0.08,0.07,0.06,0.05,0.04,0.03,0.02
M=HuggingFaceTB/SmolVLM2-2.2B-Instruct      # or HuggingFaceM4/Idefics3-8B-Llama3 (needs about 18 GB)
S="python experiments/oracle/sweep.py --model $M"
$S --check && $S --check-attn
S="$S --ids-from results/v0.2-pyramid/oracle_sweep.jsonl --v-ratios 1.0"
$S --kv-methods snapkv --kv-ratios $K --out results/v0.3-models/smolvlm2-2.2b.jsonl
$S --kv-methods pyramid --kv-ratios 1.0,0.25,0.15,0.1,0.05 --out results/v0.3-models/smolvlm2-2.2b-pyramid.jsonl
$S --kv-methods snapkv --kv-ratios $K --refeed-last --out results/v0.3-models/smolvlm2-2.2b-refeed.jsonl
python experiments/models/analyze.py > results/v0.3-models/models_analysis.txt    # CPU, about 1 min
python experiments/models/figures.py
M=Qwen/Qwen2.5-VL-3B-Instruct            # section 6: image size and model size
S="python experiments/oracle/sweep.py --ids-from results/v0.2-pyramid/oracle_sweep.jsonl --v-ratios 1.0 --kv-methods snapkv --kv-ratios $K"
$S --model $M --max-pixels 200704 --out results/v0.3-models/qwen2.5-vl-3b-px256.jsonl
$S --model $M --max-pixels 3211264 --out results/v0.3-models/qwen2.5-vl-3b-px4096.jsonl
$S --model Qwen/Qwen2.5-VL-7B-Instruct --out results/v0.3-models/qwen2.5-vl-7b.jsonl
python experiments/models/cliff.py > results/v0.3-models/cliff_analysis.txt
python experiments/models/mmbench.py        # section 7, CPU
python experiments/models/figures_mmbench.py
```

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/models_dark.png">
  <img alt="Share of the uncompressed score kept vs KV kept for three models on DocVQA and TextVQA, and MMBench with the first token read from the prefill or from the compressed cache" src="../../docs/figures/models_light.png">
</picture>

### 1. The cliff is Qwen's, not SnapKV's

| DocVQA score (share of uncompressed) | 100% | 25% | 10% | 5% | 4% | 3% | 2% |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B | 0.911 | 98% | 93% | 77% | **46%** | 31% | 28% |
| SmolVLM2-2.2B | 0.798 | 95% | 90% | 79% | 72% | 63% | 43% |
| Idefics3-8B | 0.853 | 99% | 98% | 95% | 95% | **95%** | 88% |

- **Qwen** loses 0.279 [0.215, 0.347] in the single step from 5% to 4%, against 0.045 on average for the other steps.
- **SmolVLM2** declines smoothly. Its largest step is the last one (3% → 2%, −0.154).
- **Idefics3** keeps 95% of its score at **3%** KV on both DocVQA and TextVQA.
- **Token counts alone do not explain this.** With about 45 tokens left, Idefics3 (47) keeps 88% of DocVQA, SmolVLM2 (45)
  72% and Qwen (41) 46%. We have not isolated the cause: the models differ in size, language model, tiling and
  position encoding.

### 2. PyramidKV's loss does not generalize either

PyramidKV − SnapKV at equal memory, DocVQA + TextVQA (paired 95% CI):

| | 25% | 15% | 10% | 5% |
|---|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B | −0.087 [−0.116, −0.058] | −0.174 [−0.216, −0.133] | −0.252 [−0.297, −0.209] | −0.240 [−0.284, −0.198] |
| SmolVLM2-2.2B | −0.026 [−0.041, −0.012] | −0.031 [−0.055, −0.008] | −0.051 [−0.081, −0.021] | −0.117 [−0.153, −0.081] |
| Idefics3-8B | −0.009 [−0.023, +0.003] | −0.002 [−0.016, +0.012] | −0.007 [−0.023, +0.008] | +0.009 [−0.007, +0.026] |

It never beats SnapKV on any model, but "much worse" holds only for Qwen. Idefics3 loses so little at these ratios that
there is little room for a difference.

### 3. MMBench was insensitive by construction

The first answer token comes from the prefill, before compression. An MMBench answer *is* that token, so its score
cannot change. In the 2000-request sweep it never did, in 6000 compressed runs. With `--refeed-last`, the first
token is read from the compressed cache too:

| MMBench, first token from the compressed cache | 100% | 10% | 7% | 6% | 5% | 2% |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B (usual protocol: 0.847 everywhere) | 0.840 | 0.827 | 0.800 | 0.667 | 0.620 | 0.680 |
| SmolVLM2-2.2B (usual protocol: 0.780 everywhere) | 0.780 | 0.780 | 0.773 | 0.767 | 0.760 | 0.627 |

Qwen's MMBench prompts are short (365 tokens on average), so at 5% little is left beyond the 16-token window.
DocVQA and TextVQA change little above 5% and drop further below it (Qwen DocVQA at 4%: 0.423 → 0.331). For single-turn
serving the usual protocol is the right one, because the first token really is free. But it is not evidence that a task
tolerates KV compression.

### 4. Task-aware allocation helps only around Qwen's cliff

Held out, with each budget set to what the static config really costs:

| Task-aware − static | 25% | 10% | 5% | 4% |
|---|:-:|:-:|:-:|:-:|
| Qwen2.5-VL-3B | −0.015 [−0.025, −0.007] | +0.001 [−0.013, +0.014] | +0.003 [−0.017, +0.022] | **+0.064 [+0.040, +0.090]** |
| SmolVLM2-2.2B | −0.013 [−0.025, −0.002] | −0.010 [−0.022, +0.001] | −0.004 [−0.020, +0.012] | +0.003 [−0.018, +0.023] |
| Idefics3-8B | +0.003 [−0.006, +0.012] | +0.003 [−0.004, +0.011] | +0.002 [−0.010, +0.013] | −0.003 [−0.015, +0.007] |

On SmolVLM2 and Idefics3 one SnapKV ratio is as good as one per task at every budget. The answer's confidence still
detects damage on all three (AUROC 0.81–0.86), but on these 450 requests a cascade does not beat its shuffled control on
SmolVLM2, and is slightly worse on Idefics3, where there is almost nothing to fix. Full tables, including the strict
protocol: [`results/v0.3-models/allocation/`](../../results/v0.3-models/allocation).

### 5. Fragile requests are partly the same across models

For each DocVQA/TextVQA request that both models answer, we take the smallest KV ratio that keeps the answer and
correlate it between models (ranked within task):

| | Rank correlation | Given the answer's length |
|---|:-:|:-:|
| Qwen / SmolVLM2 | +0.61 [+0.50, +0.70] | +0.36 [+0.22, +0.49] |
| Qwen / Idefics3 | +0.52 [+0.42, +0.62] | +0.34 [+0.18, +0.48] |
| SmolVLM2 / Idefics3 | +0.50 [+0.37, +0.60] | +0.32 [+0.16, +0.45] |

**Answer length is the strongest factor we have measured** (+0.69 to +0.71 on Qwen): every extra token is one more read
of the compressed cache. What remains after length is still shared by unrelated models, so fragility is partly a property
of the request.

### 6. Where Qwen's cliff comes from: a token floor, not a ratio

[`cliff.py`](cliff.py) re-runs Qwen2.5-VL-3B with images capped at 256 and 4096 visual patches (default 1024), and
Qwen2.5-VL-7B at the default size, on the same 300 DocVQA and TextVQA requests. The cliff is where the score first
falls below 75% of the uncompressed score:

| Qwen2.5-VL | Median prompt (DocVQA) | DocVQA cliff | TextVQA cliff |
|---|:-:|:-:|:-:|
| 3B, small images | 290 tokens | 25% → 15% (72 → 44 tokens) | 25% → 15% (70 → 42 tokens) |
| 3B, default | 1045 tokens | 5% → 4% (52 → 42 tokens) | 7% → 6% (72 → 62 tokens) |
| 3B, large images | 4071 tokens | none down to 2% (81 tokens) | 7% → 6% (72 → 62 tokens) |
| 7B, default | 1045 tokens | 5% → 4% (52 → 42 tokens) | 5% → 4% (51 → 41 tokens) |

**The cliff moves with the image and stays at about 40–70 tokens.** Qwen needs that many KV tokens to answer, however
large the image (TextVQA images rarely reach the large cap, so they do not move). Its cliff appears at 4–5% only
because the default image gives about 1000 tokens. The 7B model has the same floor but degrades more gently above it.
SmolVLM2 and Idefics3 keep 72% and 88% of their DocVQA score with about 45 tokens, so the floor is lower for them.

A per-request rule built on this ("never fewer than F tokens") did not beat static SnapKV on our coarse grid of ratios,
so we do not report it as a method.

### 7. Which MMBench abilities need the KV cache?

Under the first-token protocol (section 3) MMBench does depend on the cache. [`mmbench.py`](mmbench.py) groups its
150 requests into MMBench's six ability groups and asks what share of the uncompressed correct answers stays correct
(luck-free; [`mmbench_analysis.txt`](../../results/v0.3-models/mmbench_analysis.txt)):

| Ability (n) | Qwen2.5-VL-3B at 10% / 5% KV | SmolVLM2-2.2B at 10% / 5% KV |
|---|:-:|:-:|
| Coarse perception (41) | 97% / **67%** [51%, 82%] | 100% / 100% |
| Fine-grained perception, single instance (38) | 100% / 81% [67%, 93%] | 100% / 97% |
| Fine-grained perception, cross instance (10) | 100% / 86% [50%, 100%] | 100% / 80% |
| Attribute reasoning (28) | 100% / **64%** [45%, 81%] | 100% / 100% |
| Relation reasoning (14) | 92% / 83% [60%, 100%] | 100% / 100% |
| Logic reasoning (19) | 100% / 80% [57%, 100%] | 100% / 91% |
| **All (150)** | 98% / **74%** [66%, 81%] | 100% / 97% [94%, 100%] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/mmbench_abilities_dark.png">
  <img alt="Share of MMBench correct answers kept at 5% KV per ability group for Qwen2.5-VL-3B and SmolVLM2-2.2B" src="../../docs/figures/mmbench_abilities_light.png">
</picture>

**No ability is spared, and fine-grained perception is not the most fragile.** The intuition that dropping KV hurts
OCR and localization first does not hold: on Qwen, coarse perception and attribute reasoning lose the most, though
every interval overlaps. What breaks is the model's ability to read *any* answer from fewer than its token floor
(section 6), not a particular kind of visual detail. At 3% Qwen keeps 81% overall, more than at 5%: 17 requests change
between the two (13 recover, 4 break), so the curve is not monotonic at this size. Idefics3 has no first-token run.

## Limits

- Three model families that differ in many ways at once. Section 6 explains where Qwen's cliff sits, not why the
  other families need fewer tokens.
- 150 requests per task; one SnapKV window (16) and pooling setting for every model.
- Idefics3's strict-protocol run was not done.
- Escalation still uses Qwen only. Serving on all three models: [`experiments/serving/`](../serving/README.md).
