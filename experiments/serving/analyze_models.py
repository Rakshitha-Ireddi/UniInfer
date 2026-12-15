"""Summarize the cross-model serving runs (CPU): throughput and score per SnapKV ratio, per model.

    python experiments/serving/analyze_models.py > results/v0.3-serving-models/serving_models_analysis.txt

For each model: requests per second (median of the repeats) and the score kept, both relative to the same model
uncompressed in the same pool. "Best within 2 points" is the fastest ratio whose score is at most 0.02 below the
uncompressed score (paired 95% CI shown).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from uniinfer.stats import paired_diff

RES = Path(__file__).resolve().parents[2] / "results" / "v0.3-serving-models"
MODELS = ("Qwen2.5-VL-3B-Instruct", "SmolVLM2-2.2B-Instruct", "Idefics3-8B-Llama3")
TOL = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    a = ap.parse_args()
    res, out = Path(a.res), {}
    for name in MODELS:
        if not (res / f"{name}.jsonl").exists():
            continue
        meta = json.load(open(res / f"{name}_meta.json"))
        by = defaultdict(list)
        for line in open(res / f"{name}.jsonl"):
            r = json.loads(line)
            by[r["workload"], r["ratio"]].append(r)
        ratios = sorted({k[1] for k in by}, reverse=True)
        first = {r: next(x for x in by["short", r] if "scores" in x)["scores"] for r in ratios}
        ids = sorted(first[1.0])
        ds = np.array([i.split("-")[0] for i in ids])
        sc = {r: np.array([first[r][i] for i in ids]) for r in ratios}
        per = meta["pool_mb"] * 2**20 / meta["kv_bytes_per_token"]
        print(f"\n=== {meta['model']}: {meta['kv_bytes_per_token'] / 1024:.0f} KB of KV per token, so the "
              f"{meta['pool_mb']} MB pool holds {per:.0f} tokens; mean prompt {meta['prompt_tokens_mean']:.0f} tokens "
              f"({meta['prompt_tokens_mean'] * meta['kv_bytes_per_token'] / 2**20:.0f} MB); "
              f"{meta['n']} requests x {meta['copies']} copies; encode + prefill "
              f"{meta['prepare_s_per_request']:.2f} s per request (not timed below)")
        out[name] = dict(meta=meta, ratios={})
        for w in ("short", "long"):
            label = "natural short answers" if w == "short" else f"{meta['gen']} tokens per request"
            print(f"  {label}:")
            print(f"    {'KV kept':>7s} {'req/s':>8s} {'(range)':>17s} {'x full':>7s} {'batch':>6s} {'score':>6s} "
                  f"{'vs uncompressed [95% CI]':>27s}")
            base = np.median([x["req_per_s"] for x in by[w, 1.0]])
            best = None
            for r in ratios:
                rate = [x["req_per_s"] for x in by[w, r]]
                d = paired_diff(sc[r], sc[1.0], groups=ds)
                batch = float(np.median([x["mean_active"] for x in by[w, r]]))
                row = dict(req_per_s=float(np.median(rate)), range=[min(rate), max(rate)],
                           speedup=float(np.median(rate) / base), batch=batch,
                           score=float(sc[r].mean()), diff=d)
                out[name]["ratios"].setdefault(w, {})[str(r)] = row
                if d["diff"] >= -TOL and (best is None or row["speedup"] > best[1]["speedup"]):
                    best = (r, row)
                print(f"    {r:7.0%} {row['req_per_s']:8.2f} [{min(rate):7.2f}, {max(rate):7.2f}] "
                      f"{row['speedup']:6.1f}x {row['batch']:6.1f} {row['score']:6.3f} "
                      f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
            out[name].setdefault("best", {})[w] = dict(ratio=best[0], **best[1])
            print(f"    fastest within {TOL:.0%} points of uncompressed: KV {best[0]:.0%}, {best[1]['speedup']:.1f}x")
    json.dump(out, open(res / "serving_models_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
