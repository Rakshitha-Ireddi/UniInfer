"""Do visual-token pruning and KV eviction interact? Is the best pair different from the best of each? (CPU,
committed data; open research question 2.)

The v0.2 baseline sweeps ran every pair (visual method x ratio) x (KV method x ratio) on the same 450 Qwen2.5-VL-3B
requests: 25-75% on both sides, and SnapKV further down to 15%, 10% and 5% (`v0.2-baselines-low`). For each
pair we compare the combined loss with the sum of the two single-operator losses:

    interaction I = drop(v, k) - drop(v) - drop(k)       per request, then averaged; paired bootstrap CI

I > 0: the losses compound (the pair loses more than the two alone); I < 0: they overlap (the same requests break).
Then the pair is compared at matched KV memory with SnapKV alone, interpolated per request on the fine SnapKV grid
of `v0.3-scale` (the same requests), and on predicted end-to-end speedup with the cost model of
`experiments/serving/bound.py` (encode + the pair's own prefill + decode at its KV; Finding 25).

DocVQA and TextVQA only (300 requests): MMBench's one-letter answer is read from the prefill, so KV eviction cannot
change it here (Finding 26) and every KV interaction would be zero by construction. Scores are luck-free.

    python experiments/baselines/interaction.py    # results/v0.2-baselines/interaction.{txt,json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "serving"))
from resolution import decode_rate  # noqa: E402

from uniinfer.stats import paired_diff  # noqa: E402

REPO = HERE.parents[1]
RES = REPO / "results"
GRID = RES / "v0.2-baselines" / "oracle_sweep.jsonl"
LOW = RES / "v0.2-baselines-low" / "oracle_sweep.jsonl"      # the same pairs with SnapKV at 15%, 10%, 5%
FINE = RES / "v0.3-scale" / "oracle_sweep.jsonl"
SERVE = RES / "v0.3-serving-models" / "serving_models_results.json"
OUT = RES / "v0.2-baselines"
TASKS = ("docvqa", "textvqa")
V_METHODS = ("uniform", "dissim", "attn")
V_NAMES = {"uniform": "uniform", "dissim": "redundancy (dissim)", "attn": "FastV-style (attn)"}
K_METHODS = ("snapkv", "l2norm")
RATIOS = (0.75, 0.5, 0.25)
KV_RATIOS = {"snapkv": (0.75, 0.5, 0.25, 0.15, 0.1, 0.05), "l2norm": RATIOS}
FINE_RATIOS = (1.0, 0.5, 0.25, 0.15, 0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02)


def load(path):
    return {(r := json.loads(line))["id"]: r for line in open(path)}


def find(rec, v, vr, km, kr):
    """The config (v method @ ratio, KV method @ ratio). KV 100% is the same cache for every KV method."""
    for c in rec["configs"]:
        if (c["v_method"] == v and abs(c["v_ratio"] - vr) < 1e-9 and abs(c["kv_ratio"] - kr) < 1e-9
                and (kr >= 1.0 or c["kv_method"] == km)):
            return c
    raise KeyError((rec["id"], v, vr, km, kr))


class Data:
    def __init__(self):
        grid, fine, low = load(GRID), load(FINE), load(LOW)
        for i, r in grid.items():   # merge the low-ratio pairs into the grid (KV 100% rows are duplicates)
            if i in low:
                r["configs"] = r["configs"] + [c for c in low[i]["configs"] if c["kv_ratio"] < 1.0]
        self.ids = [i for i in grid if grid[i]["dataset"] in TASKS and i in fine]
        self.task = np.array([grid[i]["dataset"] for i in self.ids])
        self.grid, self.fine = [grid[i] for i in self.ids], [fine[i] for i in self.ids]
        ref = [find(r, "full", 1.0, "l2norm", 1.0) for r in self.grid]
        self.full = np.array([c["score"] for c in ref])
        self.full_kv = np.array([c["kv_len"] for c in ref], float)
        self.encode = np.array([r["encode_s"] for r in self.grid])

    def config(self, v, vr, km, kr, recs=None):
        """Luck-free score, relative KV and prefill seconds per request."""
        cs = [find(r, v, vr, km, kr) for r in (recs or self.grid)]
        return (np.minimum([c["score"] for c in cs], self.full), np.array([c["kv_len"] for c in cs]) / self.full_kv,
                np.array([c["prefill_s"] for c in cs]))

    def snapkv_at(self, rel):
        """SnapKV alone at relative KV `rel` (per request), linear between neighbouring fine-grid ratios."""
        S = np.stack([self.config("full", 1.0, "snapkv", r, self.fine)[0] for r in FINE_RATIOS], 1)
        xs = np.array(FINE_RATIOS)[::-1]
        return np.array([np.interp(q, xs, s[::-1]) for q, s in zip(rel, S)])


def main():
    d = Data()
    serve = json.load(open(SERVE))["Qwen2.5-VL-3B-Instruct"]
    prompt = serve["meta"]["prompt_tokens_mean"]
    _, _, pre_full = d.config("full", 1.0, "l2norm", 1.0)

    def e2e(rel, pre, w):
        """Predicted serial end-to-end speedup over the full model (bound.py's model, means over requests)."""
        dec = lambda r: 1 / decode_rate(serve["ratios"][w], prompt, r * prompt)[0]  # noqa: E731
        return float((d.encode + pre_full + dec(1.0)).mean() / (d.encode + pre + dec(rel.mean())).mean())

    n = len(d.ids)
    res = dict(n=n, tasks=list(TASKS), full=float(d.full.mean()), single={}, pairs=[])
    lines = [f"Qwen2.5-VL-3B, {n} requests ({', '.join(f'{(d.task == t).sum()} {t}' for t in TASKS)}), luck-free; "
             f"uncompressed {d.full.mean():.3f}",
             "interaction I = drop(pair) - drop(visual) - drop(KV): > 0 the losses compound, < 0 they overlap",
             "vs SnapKV alone: the pair minus SnapKV alone at the same relative KV per request (fine grid)",
             "end to end: predicted serial speedup over the full model, short answers / 64 tokens (bound.py model)\n",
             "## single operators",
             "  operator                   kept   score   drop    rel KV   prefill s   e2e short  e2e 64 tok"]
    singles = [("visual", v, r) for v in V_METHODS for r in RATIOS] + [("kv", k, r) for k in K_METHODS
                                                                        for r in KV_RATIOS[k]]
    for kind, m, r in singles:
        s, c, p = d.config(m, r, "l2norm", 1.0) if kind == "visual" else d.config("full", 1.0, m, r)
        row = dict(kind=kind, method=m, ratio=r, score=float(s.mean()), drop=float(d.full.mean() - s.mean()),
                   rel_kv=float(c.mean()), prefill_s=float(p.mean()), e2e_short=e2e(c, p, "short"),
                   e2e_long=e2e(c, p, "long"))
        res["single"][f"{kind}:{m}@{r:g}"] = row
        name = V_NAMES[m] if kind == "visual" else m
        lines.append(f"  {name:24s}  {r:4.0%}   {row['score']:.3f}  {row['drop']:+.3f}   {row['rel_kv']:5.2f}    "
                     f"{row['prefill_s']:.3f}      {row['e2e_short']:5.2f}      {row['e2e_long']:5.2f}")

    lines += ["", "## pairs: visual x KV",
              "  visual                kept  KV      kept   score   rel KV  sum of drops  pair drop  "
              "interaction [95% CI]       vs SnapKV alone [95% CI]   e2e short  e2e 64 tok"]
    for v in V_METHODS:
        for vr in RATIOS:
            sv, _, _ = d.config(v, vr, "l2norm", 1.0)
            for km in K_METHODS:
                for kr in KV_RATIOS[km]:
                    sk, _, _ = d.config("full", 1.0, km, kr)
                    s, c, p = d.config(v, vr, km, kr)
                    inter = paired_diff(sv + sk - d.full, s, groups=d.task)   # = drop(pair) - drop(v) - drop(k)
                    snap = paired_diff(s, d.snapkv_at(c), groups=d.task)
                    row = dict(v_method=v, v_ratio=vr, kv_method=km, kv_ratio=kr, score=float(s.mean()),
                               rel_kv=float(c.mean()), kv_tokens=float(np.median(c * d.full_kv)),
                               sum_of_drops=float(2 * d.full.mean() - sv.mean() - sk.mean()),
                               pair_drop=float(d.full.mean() - s.mean()), interaction=inter, vs_snapkv=snap,
                               prefill_s=float(p.mean()), e2e_short=e2e(c, p, "short"), e2e_long=e2e(c, p, "long"))
                    res["pairs"].append(row)
                    lines.append(
                        f"  {V_NAMES[v]:20s}  {vr:4.0%}  {km:6s}  {kr:4.0%}   {row['score']:.3f}   {row['rel_kv']:5.2f}"
                        f"    {row['sum_of_drops']:+.3f}      {row['pair_drop']:+.3f}    {inter['diff']:+.3f} "
                        f"[{inter['low']:+.3f}, {inter['high']:+.3f}]    {snap['diff']:+.3f} [{snap['low']:+.3f}, "
                        f"{snap['high']:+.3f}]     {row['e2e_short']:5.2f}      {row['e2e_long']:5.2f}")
    sn = [p for p in res["pairs"] if p["kv_method"] == "snapkv"]
    comp = [p for p in sn if p["interaction"]["low"] > 0]
    beat = [p for p in res["pairs"] if p["vs_snapkv"]["low"] > 0]
    lines += ["", "## summary",
              f"  pairs with SnapKV whose losses compound (interaction CI above 0): {len(comp)} of {len(sn)}; "
              f"overlap (CI below 0): {sum(p['interaction']['high'] < 0 for p in sn)}",
              "  compounding pairs (visual kept, SnapKV kept, median KV tokens): " + ", ".join(
                  f"{p['v_method']} {p['v_ratio']:.0%} + {p['kv_ratio']:.0%} ({p['kv_tokens']:.0f})" for p in comp),
              f"  pairs that beat SnapKV alone at the same KV memory (CI above 0): {len(beat)} of {len(res['pairs'])}",
              f"  largest SnapKV-pair interaction: {max(p['interaction']['diff'] for p in sn):+.3f}; best pair vs "
              f"SnapKV alone: {max(p['vs_snapkv']['diff'] for p in res['pairs']):+.3f}"]
    res["summary"] = dict(compounding_snapkv_pairs=len(comp), snapkv_pairs=len(sn), pairs_beating_snapkv=len(beat))
    # the fine SnapKV curve, for the figure
    res["snapkv_curve"] = []
    for r in FINE_RATIOS:
        s, c, p = d.config("full", 1.0, "snapkv", r, d.fine)
        res["snapkv_curve"].append(dict(ratio=r, score=float(s.mean()), rel_kv=float(c.mean()),
                                        e2e_short=e2e(c, pre_full, "short"), e2e_long=e2e(c, pre_full, "long")))
    json.dump(res, open(OUT / "interaction.json", "w"), indent=2)
    txt = "\n".join(lines)
    (OUT / "interaction.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
