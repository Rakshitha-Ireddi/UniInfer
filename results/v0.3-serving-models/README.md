# Results: throughput in the same 1 GB KV pool for three models (v0.3)

Write-up: [`experiments/serving/`](../../experiments/serving/README.md#three-models-in-the-same-kv-memory).

| File | Contents |
|---|---|
| `<model>.jsonl` | One line per run: workload, SnapKV ratio, repeat, seconds, requests/s, batch, score; per-request scores in repeat 0 |
| `<model>_meta.json` | GPU, library versions, pool size in tokens, KV bytes per token, mean prompt length, prefill time |
| `serving_models_analysis.txt`, `serving_models_results.json` | Output of `experiments/serving/analyze_models.py` |
| `bound.txt`, `bound.json` | Output of `experiments/serving/bound.py`: predicted end-to-end speedups from these decode rates and the sweeps' encode and prefill timings (CPU, no new GPU run) |
| `resolution.txt`, `resolution.json` | Output of `experiments/serving/resolution.py`: 256 vs 1024 image patches against SnapKV and a resolution cascade, on the same end-to-end cost model (Qwen2.5-VL-3B, 450 requests; CPU, no new GPU run) |

150 held-out requests (50 each from TextVQA, DocVQA, MMBench; escalation run, shuffle seed 1), 4 copies each,
3 repeats in random order, one RTX A5000. Every model printed `SERVING PASS` first.
