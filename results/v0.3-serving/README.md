# Results: throughput under a fixed KV-memory cap (v0.3)

Write-up: [`experiments/serving/`](../../experiments/serving/README.md).

| File | Contents |
|---|---|
| `runs.jsonl` | One line per run: 2 loads × 2 pool sizes × 12 policies × 3 repeats, with timing, batch size and score (per-request scores in repeat 0) |
| `runs_meta.json` | Model, GPU, versions, policies |
| `serving_analysis.txt`, `serving_results.json` | Output of `analyze.py` |
| `first_run/` | The first run, before early stop existed and with a weaker baseline for cascades |
