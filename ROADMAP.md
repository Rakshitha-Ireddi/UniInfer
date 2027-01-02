# Roadmap

UniInfer is a research project developed in the open. Items are **plans, not promises**: each research
item states the question it answers, and results may change the plan. Want to take something on? Comment
on its issue, or open one, so we don't duplicate work.

Legend: ✅ done · 🚧 in progress · 📋 planned · 💡 open idea (needs an owner)

---

## v0.1: Is per-request allocation worth it? ✅

- ✅ Qwen2.5-VL runtime with explicit prefill/compress/decode, token-identical to `generate()`
- ✅ Visual-token selection (uniform, redundancy) and L2-norm KV eviction
- ✅ 450-request × 28-config oracle sweep over TextVQA, DocVQA and MMBench
- ✅ Budgeted selection (Lagrangian) and learned selector, request-grouped CV
- ✅ **Result:** large oracle headroom; learned selection gains +6–9 pts over static, but most of it comes from
  task-level reallocation (see README)

## v0.2: Close the oracle gap with per-request signals 🚧

The central research question: **what cheap signal tells us, before answering, that a request is fragile?**

- ✅ **Confidence-driven cascade** ([results](experiments/cascade/README.md)). Answer log-prob detects damage
  (AUROC 0.85), but when retries are paid in full it adds nothing over a shuffled control. It helps
  (+1.4 to +3.2 pts) only when memory is freed before the retry, so the bottleneck is **escalation cost**.
- ✅ **Learned stopping rule** (`experiments/escalation/stopping.py`): every free signal plus the task ranks a little
  better than the min log-prob alone, but adds at most 1 point on held-out requests (CI includes 0). One signal is enough.
- 📋 **Early-exit probe.** Run the first k layers on the *pruned* sequence and read text→image attention
  mass as a fragility signal (cost ≪ full prefill, unlike T3).
- 📋 **OCR-density and fine-detail signals.** Text-region density, edge energy and resolution vs question type.
- 📋 **Direct "cheapest safe config" classification** instead of score regression; calibration analysis.
- ✅ **Strong compression baselines: SnapKV and FastV-style** ([results](experiments/baselines/README.md)).
  Attention is rebuilt on SDPA (ADR-0009, gated by `--check-attn`). SnapKV removes most of the headroom at
  ≥15% memory. **Every per-request method from here on is evaluated with SnapKV in the grid, near its cliff
  (about 4–7% KV).**
- ✅ **Finer low budgets:** SnapKV at 2–9% in 1-point steps. It found the cliff (5% → 4%) and showed that
  coarse-grid task-aware gains at 7.5–10% were mostly grid effects.
- ✅ **Cascades re-run with SnapKV:** confidence still detects damage (AUROC 0.83). With memory freed before a
  retry it beats the shuffled control by +2 to +4 points at 3 of 6 budgets.
- ✅ **PyramidKV** (per-layer budgets): 6–17 points *worse* than SnapKV at equal memory on Qwen2.5-VL; the
  LLM "pyramid" prior does not transfer.
- 💡 **Learned per-layer budgets:** measure each layer's sensitivity (or invert the pyramid) instead of
  assuming one; the static analogue of per-request allocation.
- 📋 **More baselines:** Ada-KV (per-head budgets; needs ragged heads in the cache), SparseVLM, VisionZip,
  exact mid-forward FastV.
- ✅ **"Needs almost no KV" detector from request features:** near chance within a task (AUROC 0.43–0.66),
  and T1–T3 selectors still do not beat the task label on the SnapKV grid. The usable per-request signal is
  the cheap answer's confidence, which moves the focus to cascades with cheap escalation (v0.3).
- ✅ **Why does Qwen2.5-VL have a cliff?** It is a floor of about 40–70 KV tokens: it moves with the image size and
  holds at 7B (`experiments/models/cliff.py`).
- 💡 **Why do Idefics3 and SmolVLM2 need fewer tokens?** Tiling, the SigLIP encoder and position encoding are untested.
- 📋 **Cliff-aware allocation:** model each task's score-vs-KV curve and place requests just above their
  cliff; compare with the Lagrangian oracle. Finding 28 says to budget in absolute KV tokens, not ratios: any
  composition of operators compounds below about 100 tokens.
- 🚧 **Scale and generalize:** ✅ 500 requests per dataset plus ChartQA on the SnapKV grid
  (`experiments/scale`): the cliff and the 4% task-aware gain hold; the KV-only cascade gain is about
  1 point. ✅ Two more models, SmolVLM2-2.2B and Idefics3-8B (`experiments/models`): the cliff, PyramidKV's large loss
  and the task-aware gain are specific to Qwen2.5-VL. 📋 InfoVQA and MathVista.
- ✅ **Statistics:** bootstrap CIs in `analyze.py` (#4); paired tests vs task-aware and a shuffled control for cascades.

## v0.3: Make it real in serving 🚧 (v0.3.0 released 2026-12-30, v0.3.1 2027-01-02)

The memory saving matters when many requests share a KV pool. Show it end to end.

- ✅ **Cheap escalation** (motivated by v0.2): one prefill, the escalation cache parked in pinned CPU memory,
  the cheap cache freed before the retry (`uniinfer.runtime.escalation`). On new requests a retry costs
  about 1 ms instead of a 0.5 s re-prefill, and confidence-chosen escalation beats random escalation at
  equal cost by 2–3 points (`experiments/escalation`).
- ✅ Batched decode with **heterogeneous per-request KV lengths** and admission control under a fixed KV-memory cap
  (`uniinfer.runtime.serving`, `experiments/serving`): SnapKV at 15% serves 4–6x more requests on the decode side.
- ✅ **Escalation under load:** the cascade mostly ties or loses to simpler policies of equal throughput.
- ✅ **Serving on three models:** in the same 1 GB pool, Idefics3-8B at 5% KV serves 14–20x more requests with no
  measurable loss; Qwen2.5-VL-3B 3x (`experiments/serving/models.py`).
- 📋 **Multi-turn:** later turns read only the compressed cache, so every token pays for compression (`--refeed-last`
  is the first step).
- 💡 **Throughput-aware cascades:** fit thresholds on measured time × memory instead of peak memory.
- ✅ **What survives end to end, predicted** (`experiments/serving/bound.py`): from committed timings, the 3–14x
  decode-side gains become 1.2–2.3x end to end on one GPU, at most 1.15x for short answers. The vision encoder sets
  the ceiling.
- 🚧 **Poisson arrivals and end-to-end serving** (prefill included; `serve_online`, ADR-0013): runtime and tests done,
  GPU runs on three models pending (`experiments/serving/online.py`); they test the prediction above.
- 🚧 **Encoder-side reduction:** the processor and vision encoder take 0.34–0.39 s per request, more than the prefill
  on two of three models. ✅ A size-aware **resolution cascade** (256 image patches first, 1024 when a learned rule
  doubts the answer) is predicted to serve 1.30x more short-answer requests end to end at −0.8 points [−2.7, +1.2],
  where no SnapKV ratio passes 1.03x (`experiments/serving/resolution.py`, Finding 27). 📋 Measure it in `online.py`;
  reuse the low-resolution attempt on escalation; the same on SmolVLM2 and Idefics3 (fewer tiles); caching encoder
  outputs for repeated images; pruning inside the vision tower.
- 📋 vLLM integration (paged KV plus per-request token budgets)
- 📋 Latency and energy on a dedicated GPU (prefill/decode split, TTFT/TPOT)
- 💡 Selector overhead budget: the controller must cost less than 2% of the request

## v0.4: Compression foundation 📋

Bring weight compression in as a *static* axis that the per-request controller works around (ADR-0001).

- 📋 INT8/INT4 weight quantization (RTN, AWQ, GPTQ) with packed checkpoints
- 📋 KV-cache quantization (INT8/INT4, group-wise) as an extra per-request knob
- 📋 Fused INT4 dequant-GEMM Triton kernel and roofline analysis
- 💡 Nested ("any-precision") weights, which would make per-request weight precision feasible

## v1.0: Benchmark and paper 📋

- 📋 `uniinfer-bench`: standard protocol for adaptive-compression methods (oracle, luck-free scoring,
  realized-cost reporting)
- 📋 Paper: problem formulation, oracle headroom across models/operators, per-request selector, serving results

---

## Good first issues

- Add a compression operator, for example **random** visual-token pruning (a sanity baseline) or **recent-window** KV
- Add a dataset loader (InfoVQA) with its official metric in `uniinfer/metrics.py` (ChartQA ✅ #3)
- ~~Plot per-category MMBench sensitivity from the committed JSONL~~ ✅ `experiments/models/mmbench.py` (Finding 26)
- ~~Bootstrap confidence intervals in `analyze.py`~~ ✅ #4
- A notebook showing which DocVQA questions are fragile and why

## Open research questions

1. Is fragility a property of the **image**, the **question**, or their **interaction**?
2. Do visual-token pruning and KV eviction interact? (Is the best pair different from the best of each?) ✅ Answered
   (`experiments/baselines/interaction.py`, Finding 28): the losses add above about 160 KV tokens and compound below
   100, and no pair beats SnapKV alone at the same memory.
3. How much of the oracle gap is **irreducible** without running the full model?
4. Do allocation policies transfer across models? First answer: which requests are fragile partly does (rank
   correlation 0.50–0.61), how much KV a model needs does not (`experiments/models`).
