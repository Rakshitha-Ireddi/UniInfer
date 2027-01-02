# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/).

## [Unreleased]

## [0.3.1] - 2027-01-02

Encoder-side reduction and the visual × KV interaction, both from committed data (no new GPU run): Findings 27–28.

### Added
- `experiments/baselines/interaction.py` and `figures_interaction.py`: every visual-pruning × KV-eviction pair
  against the sum of its parts, against SnapKV alone at the same KV memory, and its predicted end-to-end speedup
  (`results/v0.2-baselines/interaction.{txt,json}`, figures `interaction_*.png` and `pairs_frontier_*.png`).
- `experiments/serving/resolution.py` and `figures_resolution.py`: image resolution (256 vs 1024 patches) against
  SnapKV on the end-to-end cost model of `bound.py`, and a size-aware resolution cascade with a min-log-prob rule, a
  learned rule, a random control and an oracle (`results/v0.3-serving-models/resolution.{txt,json}`, figure
  `serving_resolution_*.png`).

### Changed
- README status badge now reads v0.3 (it still said v0.1).
- Version 0.3.1 in `pyproject.toml`, `uniinfer.__version__`, `CITATION.cff` and the README citation.

### Findings
- **27 (prediction):** for short answers, a resolution cascade beats KV compression end to end on Qwen2.5-VL-3B:
  1.30x at −0.8 points [−2.7, +1.2] with 28% of requests escalated, against at most 1.03x for any SnapKV ratio. With
  64-token answers the two tie. A learned stopping rule beats the min log-prob here (28% vs 36% escalated).
- **28:** visual pruning and SnapKV losses add while the pair keeps 160+ KV tokens and compound below 100 (all 27
  such pairs; +14.5 points on average, up to +31). No pair beats SnapKV alone at the same KV memory (0 of 81).

## [0.3.0] - 2026-12-30

v0.3: make it real in serving. Cheap escalation, batched decode in one KV pool, three model families, end-to-end
serving runtime, and Findings 14–26. Correctness gates passed for every new model and serving path.

### Added
- `experiments/serving/bound.py` and `figures_bound.py`: predicted end-to-end speedups from the committed encode,
  prefill and decode timings (`results/v0.3-serving-models/bound.{txt,json}`, figure `serving_bound_*.png`).
- `experiments/models/mmbench.py` and `figures_mmbench.py`: MMBench sensitivity per ability group under the
  first-token protocol (`results/v0.3-models/mmbench_*`, figure `mmbench_abilities_*.png`).
- README: a current architecture diagram (arrival → encoder → visual selection → prefill → KV compression → pool →
  packed decode → escalation) and a per-request GPU-time breakdown; the component table covers SnapKV, escalation and
  serving.
- Attention-guided operators on SDPA via attention reconstruction (ADR-0009): `WindowQueryCapture`,
  `window_attention`, `compress_kv_snapkv` (SnapKV), and `select_visual_tokens(..., "attn")` (FastV-style).
- `QwenVLRunner.check_attention` and `sweep.py --check-attn`: correctness gate for the reconstruction
  (rebuilt attention output vs the model's own, every layer).
- `sweep.py --v-methods/--kv-methods`; config keys name non-default KV methods (`attn@0.50|snapkv@0.25`).
- `experiments/baselines`: operator strength, headroom per operator family with CIs, held-out allocation
  with paired CIs (task-aware minus static), infeasible-budget handling, `--extra` to merge a second sweep
  over the same requests, and three figure pairs. Results in `results/v0.2-baselines` (70 configs) and
  `results/v0.2-baselines-low` (30 low-ratio SnapKV configs; merged 100-config analysis). ADR-0009.
- `sweep.py --v-ratios/--kv-ratios`; `predictor.evaluate(..., budgets=)`.
- Fine SnapKV sweep (2–9% in 1-point steps; `results/v0.2-baselines-fine`, 149-config merged analysis).
  `analyze.py --extra` takes several sweeps, `--budgets` sets the budget list.
- `experiments/baselines/cascade_snapkv.py`: the v0.2 cascade study (real vs shuffled confidence, both cost
  models, paired tests) on the SnapKV grid at tight budgets, CPU only. New figure `cascade_snapkv_*.png`.
- PyramidKV (`compress_kv_pyramid`, `pyramid_budgets`, `kv_method="pyramid"`): SnapKV selection with a
  per-layer budget pyramid (β = 20). `kv_tokens` counts KV cost as the length averaged over layers
  (unchanged for every other operator).
- `experiments/baselines/learned_snapkv.py`: learned T1–T3 selectors on the SnapKV grid, and a within-task
  "needs almost no KV" detector.
- `experiments/baselines/pyramid.py`: paired PyramidKV-vs-SnapKV comparison; figure `pyramid_vs_snapkv_*.png`.
- `uniinfer.controller.group_frontiers` and `fit_group_cascades(..., fronts=)`: reuse per-task cascade
  frontiers across budgets (identical results; 387 s → 242 s on the 100-config run).
- `experiments/scale`: v0.3 scale-up, 2000 requests (TextVQA, DocVQA, MMBench, ChartQA × 500) on the
  KV-only SnapKV grid (13 configs). `analyze.py` (curves, headroom, held-out allocation and cascades with
  paired CIs; `--datasets`, `--ids-from` for subset checks) and `figures.py` (`scale_snapkv_*.png`).
  Results in `results/v0.3-scale`.

- Cheap-escalation results (`results/v0.3-escalation`): the end-to-end GPU run on 300 new requests,
  `experiments/escalation/transfer.py` (the fixed plan replayed on the 1050 held-out scale-sweep requests,
  against task-aware allocation and rate-matched random escalation) and `figures.py`
  (`escalation_*.png`). `analyze.py` also reports mean latency.

- Batched decode with a different KV length per request in one fixed KV pool (`uniinfer.runtime.serving`: `KVPool`,
  `serve`; ADR-0011), with admission control, cascade retries and early stop. `experiments/serving` measures
  throughput under a KV cap; results in `results/v0.3-serving`, figure `serving_*.png`.
- `uniinfer.compression.compress_kv_recent`: StreamingLLM-style attention-sink and recent-window
  KV eviction with exact token budgets, independent cache copies and CPU tests (#2).
- SmolVLM2 and Idefics3 (`uniinfer.runtime.Idefics3Runner`, `load_runner`) on a model-independent `VLMRunner` base
  (ADR-0012). `experiments/models` compares SnapKV and PyramidKV on three models; results in `results/v0.3-models`,
  figure `models_*.png` (#20).
- `sweep.py --refeed-last` (`VLMRunner.refeed_last`): read the first answer token from the compressed cache too.
- `sweep.py --ids-from`: run exactly the requests of an earlier sweep. `experiments/scale/analyze.py --strip-period`.

- The KV pool (`uniinfer.runtime.serving`) decodes models with 1-D positions too (SmolVLM2, Idefics3); `KVPool` is a
  transformers `Cache`. `experiments/serving/models.py`: throughput in the same KV memory for three models; results
  in `results/v0.3-serving-models`, figure `serving_models_*.png`.
- `experiments/models/cliff.py`: Qwen2.5-VL-3B at two more image sizes and Qwen2.5-VL-7B.
- `experiments/escalation/stopping.py`: a learned stopping rule (logistic regression on every free confidence signal
  and the task) against the answer's min log-prob, with the plan's stages fixed; results in
  `results/v0.3-escalation/stopping.{txt,json}`.
- End-to-end serving (`uniinfer.runtime.serving.serve_online`, `OnlineJob`, `poisson_arrivals`; ADR-0013): arrivals
  over time, each request's prefill on the same GPU between packed decode steps, per-request TTFT/TPOT/latency.
  `serve` and `serve_online` share the decode step; `stack_cache(..., host=False)` keeps a cache on the GPU.
  `experiments/serving/online.py`, `analyze_online.py`, `figures_online.py`.

### Changed
- Version 0.3.0 in `pyproject.toml`, `uniinfer.__version__` and `CITATION.cff` (they had stayed at 0.1.0).
- `datasets` is pinned to 5.0.1: its streaming shuffle differs between versions, so a seed alone does not fix the requests.

### Fixed
- `experiments/escalation/run.py` checks the `--exclude` path before loading the model, and `--check`
  no longer needs it.

### Verified
- Both gates pass on SmolVLM2-2.2B and Idefics3-8B. After the runtime split, Qwen2.5-VL reproduces the published sweep
  (780/780 answers and confidences on 60 requests).
- `--check-attn`: ATTENTION PASS (worst relative error 0.0117 over 36 layers × 6 samples, RTX A5000).
- `--check`: EQUIVALENCE PASS with the modified prefill. The v0.1 analysis reproduces byte-for-byte.
- All baseline sweeps (RTX A5000) reproduce every shared prediction: 12600/12600 with v0.1 and every
  overlap between the new sweeps.
- A flat pyramid (β = 1) reproduces SnapKV exactly (unit test). Decoding with per-layer KV lengths runs
  without errors on the GPU.

### Findings
- SnapKV keeps 0.850 of 0.855 at 25% KV (L2-norm: 0.590). With it, the oracle-static gap is +0.005 at 25%
  memory (was +0.217) and +0.026 [+0.015, +0.061] at 15% (was +0.316). Most of the v0.1 headroom came from
  the weak KV operator.
- SnapKV has a cliff: DocVQA falls from 0.70 to 0.43 between 5% and 4% KV; MMBench is unchanged even at 2%.
  The headroom comes back around the cliff: +0.176 [+0.146, +0.210] at 5%, +0.344 [+0.282, +0.366] at 4%.
- Held-out task-aware allocation is about 1.3 points worse than one static SnapKV config at ≥25% memory and
  +0.102 [+0.076, +0.127] better at 4% (MMBench moved to about 2% KV). Gains a coarse grid showed at 7.5–10%
  mostly vanish with 1-point steps (+0.089 → +0.026 at 7.5%, +0.024 → +0.000 at 10%).
- PyramidKV (β = 20) is worse than SnapKV at equal memory: −0.058 at 25% up to −0.168 at 10% (paired CIs
  exclude 0; DocVQA −0.397 at 5%); significantly worse in 13 of 16 matched configs. Results in
  `results/v0.2-pyramid` (RTX 3090; 97.6% of shared predictions match the A5000 sweeps).
- Request features still do not beat the task label on the SnapKV grid (T2/T3: +0.035 at 5%, −0.03 at 4%,
  −0.02 at 3%), and cannot detect insensitive requests within a task (AUROC 0.43–0.66). The answer's own
  confidence after a cheap attempt can (0.83).
- Cascades on the SnapKV grid: answer min log-prob still detects damage (AUROC 0.83). With memory freed
  before a retry, real confidence beats the shuffled control at 15%, 7.5% and 5% (+0.021, +0.032, +0.037;
  Holm-corrected) and reaches 0.728 at 5% vs 0.685 static. With retries paid in full, the effect is mixed.
- FastV-style (pre-prefill) visual pruning helps only at 75% keep.
- Scale-up (2000 requests, 4 tasks): the DocVQA cliff (0.70 → 0.44 between 5% and 4%), MMBench's
  insensitivity and the 4% task-aware gain (+0.097 [+0.086, +0.109]) reproduce. ChartQA degrades early and
  has no cliff. A KV-only confidence cascade is best at every budget but beats the shuffled control by only
  +0.004 to +0.014 (6 of 7 budgets); the same holds on the v0.2 requests, so v0.2's +2–4 points came from
  its mixed grid. At B = 0.15, token rounding (SnapKV 15% costs 0.15001) excludes the 15% static config;
  with B = 0.1501 task-aware − static is +0.004.
- The 450 requests shared with v0.2 reproduce all 2250 predictions made on an A5000; 96.3% of those from
  the RTX 3090 fine sweep.
- Cheap escalation, end to end (300 new requests, A5000): a retry costs a 1.1–1.4 ms copy of the parked
  cache instead of a 510–520 ms re-prefill (escalated requests: 0.73 s vs 1.22 s median). The cascade beats
  static by +0.031 [+0.016, +0.051] at 7.5% and +0.054 [+0.030, +0.080] at 5% KV. Parked-cache and
  re-prefill modes give identical answers on every request.
- The fixed plan replayed on 1050 held-out requests (matches the GPU run on all 348 shared answers and 174
  escalation decisions): cascade − random escalation at equal cost +0.022 [+0.014, +0.032] at 7.5% and
  +0.026 [+0.017, +0.035] at 5%; cascade − task-aware +0.013 and +0.036.
- Throughput under a KV cap (decode side, A5000): SnapKV at 15% serves 4.2–6.3x more requests than uncompressed for
  about 1 point of score. Confidence cascades mostly tie or lose to simpler policies of equal throughput. This
  corrects the earlier cascade gains, which hold for peak memory per request.
- SnapKV's cliff and PyramidKV's large loss are specific to Qwen2.5-VL. At 3% KV on DocVQA, Qwen keeps 31% of its score,
  SmolVLM2 63% and Idefics3 95%. Task-aware allocation helps on neither of the other two models.
- **Correction:** MMBench's insensitivity to KV is by construction (its one-letter answer comes from the prefill).
- **Correction:** the task-aware gain at 4% on 2000 requests is +0.057 [+0.045, +0.069] at matched cost, not +0.097;
  the 4% budget had excluded the 4% static config, which really costs 4.2%.
- Qwen2.5-VL's cliff is a floor of about 40–70 KV tokens: it moves with the image size and also holds at 7B.
- In a 1 GB KV pool, the fastest ratio within 2 points of uncompressed serves 3.0x more requests on Qwen2.5-VL-3B,
  3.9x on SmolVLM2 and 13.7x on Idefics3-8B (64-token outputs; 2.7x, 4.6x, 20.4x with short answers).
- Predicted end to end on one GPU, the decode-side speedups of Finding 23 (3.0x, 3.9x, 13.7x) become 1.2x, 1.6x and
  2.3x with 64-token answers and at most 1.15x with short answers: the processor and vision encoder (0.34–0.39 s per
  request) set the ceiling. On Qwen, visual pruning beats SnapKV for short answers.
- MMBench under the first-token protocol: Qwen keeps 74% of its correct answers at 5% KV, and every ability group
  loses (coarse perception 67%, attribute reasoning 64%, single-instance fine-grained perception 81%; CIs overlap).
- A learned stopping rule ranks better than the min log-prob (AUROC 0.834 vs 0.823 at 7.5%, 0.759 vs 0.723 at 5%) but
  adds only +0.001 [−0.005, +0.007] and +0.008 [−0.001, +0.016] on 1050 held-out requests: one signal is enough.

## [0.2.0] - 2026-11-12

### Added
- `uniinfer.stats`: stratified request bootstrap (`bootstrap_ci`, `paired_diff`) and replicate-level
  re-selection of the best static config and the oracle (`best_static_replicates`, `oracle_replicates`).
  2000 replicates in about 2 s via resampling-count matrices (#4).
- `experiments/oracle/analyze.py`: 95% CIs for static / per-task / oracle and the oracle-static gap
  (`--n-boot`, `--seed`).
- Confidence signals from greedy logits (`uniinfer.signals`), stored for every config by the sweep, and
  `QwenVLRunner.run_with_confidence` (#6).
- `uniinfer.controller.cascade`: `Cascade`, `simulate`, `fit_cascade` (vectorized exhaustive search),
  `cascade_frontier`, and `fit_group_cascades` / `simulate_groups` (one cascade per task under one shared
  budget, exact frontier merge) (#6).
- `experiments/cascade`: evaluation harness with AUROC, held-out comparisons, a shuffled-confidence control,
  paired bootstrap tests, and figures. Results in `results/v0.2-cascade`. ADR-0008.
- ChartQA loader (content-hash ids) and relaxed-accuracy metric (#3).

### Findings
- The oracle-static gap is significant at every budget (e.g. +0.217 [0.180, 0.252] at 25% memory).
  Per-task static configs are **not** significantly better than one static config (CIs overlap).
- Answer-level log-prob detects compression damage (AUROC 0.845). When failed attempts are paid for, a
  cascade's gain over task-aware allocation is matched by a shuffled-confidence control. When memory is
  freed before a retry, real confidence adds +1.4 to +3.2 points (significant at 3 of 4 budgets).
- Cross-GPU check: the v0.2 sweep (RTX 3090) reproduces 95.6% of v0.1 predictions (A5000). Mean scores
  agree to within 0.007.

## [0.1.0] - 2026-11-10

### Added
- `uniinfer.runtime.QwenVLRunner`: Qwen2.5-VL runtime with explicit encode/prefill/compress/decode that
  preserves M-RoPE positions under visual-token pruning.
- `uniinfer.compression`: `select_visual_tokens` (uniform, dissim) and `compress_kv_l2norm`.
- `uniinfer.controller`: `BudgetedSelector` and Lagrangian budgeted selection.
- `uniinfer.metrics`: VQA accuracy, ANLS, multiple-choice accuracy. `uniinfer.data`: streamed loaders for
  TextVQA, DocVQA and MMBench.
- `experiments/oracle`: sweep, features, analysis, predictor and figures; results in `results/v0.1-oracle`.
- ADRs 0001–0007, CI (ruff + pytest), contribution guidelines.

### Verified
- GPU correctness gate `sweep.py --check`: **EQUIVALENCE PASS** (6/6 samples, RTX A5000).
- Refactored sweep reproduces the committed results exactly (336/336 configs on 12 re-run requests).
- 22 unit tests pass.
