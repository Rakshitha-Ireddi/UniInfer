"""End-to-end serving results: capacity, latency under Poisson load, and the highest rate that meets a latency target.

Latency target (SLO) per request, fixed per model from the uncompressed configuration so every configuration is
judged by the same bar: TTFT <= 4 x the unloaded uncompressed prefill time, and TPOT <= 100 ms. A load is
sustained when at least 90% of requests meet both.

    python experiments/serving/analyze_online.py      # results/v0.3-online/online_results.json + a text summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results" / "v0.3-online"
TTFT_X, TPOT_S, ATTAIN = 4.0, 0.100, 0.90
CONFIGS = ("full", "snapkv", "visual", "both")


def load(res: Path):
    for meta_f in sorted(res.glob("*_meta.json")):
        name = meta_f.name.removesuffix("_meta.json")
        rows = [json.loads(line) for line in open(res / f"{name}.jsonl")]
        yield name, json.load(open(meta_f)), rows


def attainment(row, slo_ttft):
    r = list(row["requests"].values())                 # [arrival, ttft, tpot, latency, score]
    return float(np.mean([t <= slo_ttft and p <= TPOT_S for _, t, p, _, _ in r]))


def sustained(pts, att):
    """The highest offered rate below the first one that misses the target (0 if the lowest already misses)."""
    first_miss = next((i for i, a in enumerate(att) if a < ATTAIN), len(att))
    return pts[first_miss - 1]["rate"] if first_miss else 0.0


def summarize(meta, rows):
    slo_ttft = TTFT_X * meta["prefill_s_median"]["full"]
    out = dict(slo=dict(ttft_s=slo_ttft, tpot_s=TPOT_S, attainment=ATTAIN), workloads={})
    for w in ("short", "long"):
        ws = [r for r in rows if r["workload"] == w]
        closed = {r["config"]: r for r in ws if r["load"] == "closed"}
        full_scores = {k: v[4] for k, v in closed["full"]["requests"].items()}
        cfgs = {}
        for c in (c for c in CONFIGS if c in closed):
            pts = sorted((r for r in ws if r["config"] == c and r["load"] != "closed"), key=lambda r: r["rate"])
            att = [attainment(r, slo_ttft) for r in pts]
            diffs = [v[4] - full_scores[k] for k, v in closed[c]["requests"].items()]
            cfgs[c] = dict(
                capacity=closed[c]["throughput"], capacity_x=closed[c]["throughput"] / closed["full"]["throughput"],
                prefill_share=closed[c]["prefill_share"], mean_batch=closed[c]["mean_active"],
                score=closed[c]["score"], score_diff=float(np.mean(diffs)), sustained_rate=sustained(pts, att),
                curve=[dict(load=r["load"], rate=r["rate"], attainment=a, ttft_p50=r["ttft_p50"],
                            ttft_p90=r["ttft_p90"], tpot_p50=r["tpot_p50"], latency_p90=r["latency_p90"],
                            throughput=r["throughput"]) for r, a in zip(pts, att)])
        base = cfgs["full"]["sustained_rate"]
        for v in cfgs.values():
            v["sustained_x"] = v["sustained_rate"] / base if base else float("nan")
        out["workloads"][w] = cfgs
    return out


def report(results) -> str:
    lines = []
    for name, r in results.items():
        m, s = r["meta"], r["slo"]
        lines.append(f"## {name}  ({m['pool_mb']} MB pool = {m['pool_tokens']} KV tokens; SLO: TTFT <= "
                     f"{s['ttft_s']:.2f} s, TPOT <= {s['tpot_s'] * 1e3:.0f} ms for {s['attainment']:.0%} of requests)")
        lines.append("  unloaded prefill (s): " + ", ".join(f"{c} {v:.3f}" for c, v in m["prefill_s_median"].items()))
        lines.append("  prompt KV tokens:     " + ", ".join(f"{c} {v:.0f}" for c, v in m["kv_len_mean"].items()))
        for w, cfgs in r["workloads"].items():
            lines.append(f"  [{w}]  config   capacity (x full)  prefill share  batch  sustained rate (x full)  "
                         f"score (diff vs full)")
            for c, v in cfgs.items():
                lines.append(f"          {c:7s}  {v['capacity']:6.2f}/s ({v['capacity_x']:4.2f}x)   "
                             f"{v['prefill_share']:6.1%}     {v['mean_batch']:5.1f}   {v['sustained_rate']:6.2f}/s "
                             f"({v['sustained_x']:4.2f}x)         {v['score']:.3f} ({v['score_diff']:+.3f})")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    res = Path(ap.parse_args().res)
    results = {}
    for name, meta, rows in load(res):
        results[name] = dict(meta=meta, **summarize(meta, rows))
    json.dump(results, open(res / "online_results.json", "w"), indent=1)
    txt = report(results)
    (res / "online_analysis.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
