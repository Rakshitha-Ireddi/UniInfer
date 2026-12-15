"""Where does Qwen2.5-VL's cliff come from? Image size and model size (CPU).

Same 450 requests, SnapKV from 100% to 2% KV:
  * Qwen2.5-VL-3B with images capped at 256, 1024 (the default of every earlier sweep) and 4096 visual patches;
  * Qwen2.5-VL-7B at the default size.
If the cliff is a fixed share of the cache, it stays at 4-5% when the image changes size. If it is a fixed number of
tokens, it moves to a larger share for small images and a smaller share for large ones.

    python experiments/models/cliff.py > results/v0.3-models/cliff_analysis.txt    # also cliff_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import OPEN, RES, capped, col, load  # noqa: E402

from uniinfer.stats import paired_diff  # noqa: E402

OUT = RES / "v0.3-models"
KNEE = 0.75                                     # "the cliff": the first ratio below 75% of the uncompressed score
RUNS = {"3B, 256 patches": [OUT / "qwen2.5-vl-3b-px256.jsonl"],
        "3B, 1024 (default)": [RES / "v0.3-scale" / "oracle_sweep.jsonl"],
        "3B, 4096 patches": [OUT / "qwen2.5-vl-3b-px4096.jsonl"],
        "7B, 1024": [OUT / "qwen2.5-vl-7b.jsonl"]}


def main():
    data = {k: load(v) for k, v in RUNS.items() if all(p.exists() for p in v)}
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    ref = next(iter(data.values()))
    ids = [i for i in ids if ref[i]["dataset"] in OPEN]
    ds = np.array([ref[i]["dataset"] for i in ids])
    ratios = sorted({k[1] for k in ref[ids[0]] if k[0] in ("full", "snapkv")}, reverse=True)
    print(f"{len(ids)} DocVQA + TextVQA requests in every run")
    res = {}
    for name, d in data.items():
        key = {r: ("full", 1.0) if r >= 1 else ("snapkv", r) for r in ratios}
        full = col(d, ids, key[1.0])
        res[name] = dict(rows={})
        print(f"\n--- Qwen2.5-VL-{name}")
        print(f"  {'KV kept':>8s} " + " ".join(f"{t + ' (median tokens)':>21s}" for t in OPEN)
              + "   change from the previous ratio (both tasks)")
        prev = None
        for r in ratios:
            s = capped(d, ids, key[r])
            kv = col(d, ids, key[r], "kv_len")
            tok = {t: float(np.median(kv[ds == t])) for t in OPEN}
            row = {t: float(s[ds == t].mean() / full[ds == t].mean()) for t in OPEN}
            step = paired_diff(s, prev, groups=ds) if prev is not None else None
            res[name]["rows"][str(r)] = dict(tokens=tok, share=row, step=step)
            print(f"  {r:8.2f} " + " ".join(f"{row[t]:6.0%} ({tok[t]:4.0f} tok)" for t in OPEN)
                  + (f"   {step['diff']:+.3f} [{step['low']:+.3f}, {step['high']:+.3f}]" if step else ""))
            prev = s
        rows = res[name]["rows"]
        for t in OPEN:
            keys = list(rows)                       # descending ratios
            below = next((k for k in keys if rows[k]["share"][t] < KNEE), None)
            above = keys[keys.index(below) - 1] if below else keys[-1]
            res[name].setdefault("knee", {})[t] = dict(ratio_above=float(above), tokens_above=rows[above]["tokens"][t],
                                                       ratio_below=below and float(below),
                                                       tokens_below=below and rows[below]["tokens"][t])
            print(f"  {t}: keeps {KNEE:.0%} of its score down to {float(above):.0%} KV ({rows[above]['tokens'][t]:.0f} "
                  "tokens)" + (f", not at {float(below):.0%} ({rows[below]['tokens'][t]:.0f} tokens)" if below else ""))
    json.dump(res, open(OUT / "cliff_results.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
