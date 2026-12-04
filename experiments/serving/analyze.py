"""Summarize the serving benchmark (CPU): throughput and quality per policy, and the fair comparison.

A cascade's retry holds memory a second time, so "same average KV budget" does not mean "same throughput".
Each adaptive policy is therefore compared with the best simpler alternative that is at least as fast: a single
policy, or a random mix of two (seconds per request add up linearly). Simpler means one ratio for everybody; for a
cascade, which also sets ratios per task, it includes the task-aware policies. Differences are paired per request
with stratified bootstrap CIs; they do not include timing noise (the spread over repeats is printed).

    python experiments/serving/analyze.py > results/v0.3-serving/serving_analysis.txt
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from uniinfer.stats import paired_diff

RES = Path(__file__).resolve().parents[2] / "results" / "v0.3-serving"


def best_mix(spr: dict, scores: dict, limit: float):
    """Best mean score among the policies in `spr` and two-way mixes using at most `limit` seconds per request.

    Returns (label, per-request expected scores), or None if all of them are slower.
    """
    best = None
    for p in spr:
        if spr[p] <= limit and (best is None or scores[p].mean() > best[1].mean()):
            best = (p, scores[p])
    for a, b in itertools.permutations(spr, 2):       # a too slow, b fast enough: mix until it just fits
        if spr[a] > limit >= spr[b]:
            w = (limit - spr[b]) / (spr[a] - spr[b])
            s = w * scores[a] + (1 - w) * scores[b]
            if best is None or s.mean() > best[1].mean():
                best = (f"{w:.0%} {a} + {1 - w:.0%} {b}", s)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    a = ap.parse_args()
    res = Path(a.res)
    meta = json.load(open(res / "runs_meta.json"))
    by = defaultdict(list)
    for line in open(res / "runs.jsonl"):
        r = json.loads(line)
        by[r["workload"], r["cap"], r["policy"]].append(r)
    caps = sorted({k[1] for k in by})
    pols = list(meta["policies"])
    mb = meta["kv_bytes_per_token"] / 2**20
    print(f"{meta['n']} held-out requests, each sent {meta['copies']} times, on {meta['gpu']}; "
          f"mean prompt {meta['prompt_tokens_mean']:.0f} tokens; "
          f"encode + prefill {meta['encode_prefill_s_median']:.2f} s per request (median, NOT included below)")
    out = {"meta": meta, "runs": {}}
    for w in ("short", "long"):
        for cap in caps:
            if (w, cap, pols[0]) not in by:
                continue
            print(f"\n=== {'natural short answers' if w == 'short' else str(meta['gen']) + ' tokens per request'}, "
                  f"KV pool {cap} tokens ({cap * mb:.0f} MB) ===")
            print(f"  {'policy':18s} {'req/s':>7s} {'(range)':>15s} {'vs full':>8s} {'score':>6s} {'batch':>6s} "
                  f"{'p95 s':>6s} {'retried':>7s}   vs the best simpler choice that is at least as fast")
            spr, sc, ids = {}, {}, None
            for p in pols:
                rs = by[w, cap, p]
                spr[p] = float(np.median([r["seconds"] for r in rs])) / rs[0]["jobs"]
                first = next(r for r in rs if "scores" in r)["scores"]
                ids = ids or sorted(first)
                sc[p] = np.array([first[i] for i in ids])
            ds = np.array([i.split("-")[0] for i in ids])
            static = {p: spr[p] for p in pols if p == "full" or p.startswith("static")}
            for p in pols:
                rs = by[w, cap, p]
                rate = [r["req_per_s"] for r in rs]
                rec = dict(req_per_s=1 / spr[p], lo=min(rate), hi=max(rate), speedup=spr["full"] / spr[p],
                           score=float(sc[p].mean()), mean_active=rs[0]["mean_active"], escalated=rs[0]["escalated"],
                           p50_s=float(np.median([r["p50_s"] for r in rs])),
                           p95_s=float(np.median([r["p95_s"] for r in rs])),
                           slot_steps_per_req=rs[0]["slot_steps"] / rs[0]["jobs"])
                note = ""
                if p not in static:
                    simpler = {q: spr[q] for q in pols if q in static or ("cascade" in p and "task" in q)}
                    ref = best_mix(simpler, sc, spr[p])
                    if ref is None:
                        note = "faster than every simpler policy"
                    else:
                        d = paired_diff(sc[p], ref[1], groups=ds)
                        rec["vs_simpler"] = dict(reference=ref[0], **d)
                        note = f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]  ({ref[0]})"
                out["runs"][f"{w}|{cap}|{p}"] = rec
                print(f"  {p:18s} {rec['req_per_s']:7.1f} {f'({min(rate):.1f}-{max(rate):.1f})':>15s} "
                      f"{rec['speedup']:7.1f}x {rec['score']:6.3f} {rec['mean_active']:6.1f} {rec['p95_s']:6.1f} "
                      f"{rec['escalated']:7.0%}   {note}")
    json.dump(out, open(res / "serving_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
