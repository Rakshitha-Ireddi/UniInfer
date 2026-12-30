# Results: SnapKV and PyramidKV on three models (v0.3)

The 450 v0.1/v0.2 requests on SmolVLM2-2.2B and Idefics3-8B, plus a stricter first-token protocol. Write-up:
[`experiments/models/`](../../experiments/models/README.md).

| File | Contents |
|---|---|
| `smolvlm2-2.2b.jsonl`, `idefics3-8b.jsonl` | 450 requests × 13 configs: uncompressed plus SnapKV at 50–2% KV |
| `*-pyramid.jsonl` | Uncompressed plus PyramidKV at 25, 15, 10 and 5% |
| `*-refeed.jsonl` | SnapKV grid with the first answer token read from the compressed cache (`--refeed-last`), also for Qwen2.5-VL-3B |
| `*_meta.json` | Model, GPU, image size, grid, library versions |
| `models_analysis.txt`, `models_results.json` | Output of `experiments/models/analyze.py` |
| `qwen2.5-vl-3b-px256.jsonl`, `qwen2.5-vl-3b-px4096.jsonl`, `qwen2.5-vl-7b.jsonl` | Qwen at other image sizes and at 7B (SnapKV grid) |
| `cliff_analysis.txt`, `cliff_results.json` | Output of `experiments/models/cliff.py` |
| `mmbench_analysis.txt`, `mmbench_results.json` | Output of `experiments/models/mmbench.py`: MMBench per ability group under the first-token protocol (from the `-refeed` sweeps) |
| `allocation/` | `experiments/scale/analyze.py --strip-period` per model, with budgets equal to the static configs' real cost |

Scores inside the sweep files are uncorrected; the DocVQA trailing-period fix is applied in the analysis. Hardware: one
RTX A5000. No request hit an error or OOM. Qwen2.5-VL-7B passed both gates (worst attention error 0.0027).
