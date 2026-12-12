"""Do the SnapKV findings hold beyond Qwen2.5-VL? CPU only.

Same 450 requests for every model. Qwen2.5-VL-3B comes from committed sweeps (v0.3-scale for SnapKV,
v0.2-pyramid for PyramidKV); the others from results/v0.3-models.

    python experiments/models/analyze.py > results/v0.3-models/models_analysis.txt    # also models_results.json

Questions, fixed before the sweeps finished:
  1. SnapKV's score at each KV ratio, as a share of the model's own uncompressed score.
  2. The cliff: the score lost at each one-point step from 10% to 2% KV, and the smallest ratio that keeps 90%.
  3. PyramidKV minus SnapKV at equal memory.
  4. Is fragility a property of the request? Rank correlation between models of the KV each request needs.
  5. What changes when the first answer token must also be read from the compressed cache (`--refeed-last`)?

DocVQA is rescored without a trailing period: some models end every answer with one, and ANLS counts it as an
edit ("14." scores 0.67 against "14"). Uncorrected scores are printed too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from common import REPO  # noqa: E402

from uniinfer.metrics import SCORERS  # noqa: E402
from uniinfer.stats import bootstrap_weights, paired_diff, percentile_ci  # noqa: E402

RES = REPO / "results"
OUT = RES / "v0.3-models"
TASKS = ("docvqa", "textvqa", "mmbench")
OPEN = ("docvqa", "textvqa")                     # tasks whose answers are longer than one token
MODELS = {"Qwen2.5-VL-3B": [RES / "v0.3-scale" / "oracle_sweep.jsonl", RES / "v0.2-pyramid" / "oracle_sweep.jsonl"],
          "SmolVLM2-2.2B": [OUT / "smolvlm2-2.2b.jsonl", OUT / "smolvlm2-2.2b-pyramid.jsonl"],
          "Idefics3-8B": [OUT / "idefics3-8b.jsonl", OUT / "idefics3-8b-pyramid.jsonl"]}
REFEED = {"Qwen2.5-VL-3B": OUT / "qwen2.5-vl-3b-refeed.jsonl", "SmolVLM2-2.2B": OUT / "smolvlm2-2.2b-refeed.jsonl"}
KEEP = 0.9


def load(paths) -> dict:
    """{request id: {dataset, (method, ratio): config}} over several sweeps; configs with all visual tokens only."""
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            d = out.setdefault(r["id"], {"dataset": r["dataset"]})
            for c in r["configs"]:
                if c["v_ratio"] < 1.0:
                    continue
                c["raw"] = c["score"]
                if r["dataset"] == "docvqa":
                    c["score"] = SCORERS["docvqa"](c["pred"].rstrip().removesuffix("."), r["answers"])
                d.setdefault(("full" if c["kv_ratio"] >= 1 else c["kv_method"], c["kv_ratio"]), c)
    return out


def col(data, ids, key, field="score"):
    return np.array([data[i][key][field] for i in ids], float)


def capped(data, ids, key):
    """Luck-free score: never above the request's uncompressed score."""
    return np.minimum(col(data, ids, key), col(data, ids, ("full", 1.0)))


def needed(data, ids, ratios):
    """Smallest ratio from which every larger ratio keeps the uncompressed score (1.0 if none does)."""
    full = col(data, ids, ("full", 1.0))
    need = np.ones(len(ids))
    ok = np.ones(len(ids), bool)
    for r in sorted((x for x in ratios if x < 1), reverse=True):
        ok &= col(data, ids, ("snapkv", r)) >= full - 1e-9
        need[ok] = r
    return need


def spearman_within(a, b, groups):
    """Rank correlation after ranking inside each task, so task difficulty cannot create it."""
    ra, rb = np.empty(len(a)), np.empty(len(a))
    for g in np.unique(groups):
        m = groups == g
        for src, dst in ((a, ra), (b, rb)):
            k = rankdata(src[m])
            dst[m] = k - k.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def partial(rxy, rxz, ryz):
    """Correlation of x and y after removing what z explains in both."""
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def agreement(x, y, z, groups):
    """Within-task rank correlations xy, xz, yz, and xy given z."""
    xy, xz, yz = (spearman_within(u, v, groups) for u, v in ((x, y), (x, z), (y, z)))
    return xy, xz, yz, partial(xy, xz, yz)


def ci(d):
    return f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


def curves(name, data, ids, ds, ratios, n_boot):
    full_raw = {t: float(col(data, ids, ("full", 1.0), "raw")[ds == t].mean()) for t in TASKS}
    full = {t: float(col(data, ids, ("full", 1.0))[ds == t].mean()) for t in TASKS}
    print(f"\n--- {name}: uncompressed "
          + "  ".join(f"{t} {full[t]:.3f} (as output: {full_raw[t]:.3f})" for t in TASKS))
    keys = {r: ("full", 1.0) if r >= 1 else ("snapkv", r) for r in ratios}
    tok = {r: float(np.median(col(data, ids, keys[r], "kv_len")[np.isin(ds, OPEN)])) for r in ratios}
    S = {r: capped(data, ids, keys[r]) for r in ratios}
    print(f"  {'KV kept':>8s} {'tokens':>7s} " + " ".join(f"{t:>15s}" for t in TASKS)
          + "     score (share of uncompressed); tokens: median, DocVQA + TextVQA")
    curve = {}
    for r in ratios:
        row = {t: float(S[r][ds == t].mean()) for t in TASKS}
        curve[str(r)] = dict(tokens=tok[r], **row)
        print(f"  {r:8.2f} {tok[r]:7.0f} " + " ".join(f"{row[t]:7.3f} ({row[t] / full[t]:4.0%})" for t in TASKS))
    steps, knee = {}, {}
    for t in OPEN:
        ix = np.flatnonzero(ds == t)
        steps[t] = {}
        for hi, lo in zip([r for r in ratios if r <= 0.1][:-1], [r for r in ratios if r <= 0.1][1:]):
            steps[t][f"{hi:.0%}->{lo:.0%}"] = paired_diff(S[lo][ix], S[hi][ix], groups=ds[ix])
        worst = min(steps[t], key=lambda k: steps[t][k]["diff"])
        others = [v["diff"] for k, v in steps[t].items() if k != worst]
        W = bootstrap_weights(len(ix), n_boot, 0)
        M = np.stack([W @ S[r][ix] / W.sum(1) for r in ratios], 1)    # (reps, ratios)
        pt = np.array([S[r][ix].mean() for r in ratios])

        def smallest(m):
            good = np.logical_and.accumulate(m >= KEEP * m[..., :1], axis=-1)
            return np.array(ratios)[good.sum(-1) - 1]
        lo, hi = percentile_ci(smallest(M))
        knee[t] = dict(ratio=float(smallest(pt)), low=float(lo), high=float(hi))
        print(f"  {t}: largest one-point step {worst} {ci(steps[t][worst])}; "
              f"mean of the others {np.mean(others):+.3f}; "
              f"smallest ratio keeping {KEEP:.0%}: {knee[t]['ratio']:.0%} [{lo:.0%}, {hi:.0%}]")
    return dict(uncompressed=full, uncompressed_as_output=full_raw, curve=curve, steps=steps, keep90=knee)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "models_results.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--partial", action="store_true", help="use the requests finished so far")
    a = ap.parse_args()
    data = {m: load(p) for m, p in MODELS.items() if all(x.exists() for x in p)}
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    if not a.partial:
        assert len(ids) == 450, f"{len(ids)} shared requests"
    ref = next(iter(data.values()))
    ds = np.array([ref[i]["dataset"] for i in ids])
    ratios = sorted({k[1] for k in ref[ids[0]] if k[0] in ("full", "snapkv")}, reverse=True)
    print(f"{len(ids)} shared requests (" + ", ".join(f"{t}={int((ds == t).sum())}" for t in TASKS) + ")")
    print("\n=== 1-2. SnapKV score and cliff (luck-free) ===")
    res = dict(n=len(ids), models={m: curves(m, d, ids, ds, ratios, a.n_boot) for m, d in data.items()})

    print("\n=== 3. PyramidKV - SnapKV at equal memory, DocVQA + TextVQA (luck-free, paired 95% CI) ===")
    op = [i for i, t in zip(ids, ds) if t in OPEN]
    dop = ds[np.isin(ds, OPEN)]
    res["pyramid"] = {}
    for m, d in data.items():
        rs = sorted({k[1] for k in d[ids[0]] if k[0] == "pyramid"} & {0.25, 0.15, 0.1, 0.05}, reverse=True)
        res["pyramid"][m] = {
            str(r): paired_diff(capped(d, op, ("pyramid", r)), capped(d, op, ("snapkv", r)), groups=dop) for r in rs}
        print(f"  {m:14s} " + "  ".join(f"{float(r):.0%}: {ci(v)}" for r, v in res["pyramid"][m].items()))

    print("\n=== 4. KV each request needs: rank correlation between models (within task) ===")
    res["agreement"] = {}
    names = list(data)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            both = [r for r in op if min(data[x][r]["full", 1.0]["score"], data[y][r]["full", 1.0]["score"]) >= 0.5]
            g = np.array([ref[r]["dataset"] for r in both])
            nx, ny = needed(data[x], both, ratios), needed(data[y], both, ratios)
            lx = np.array([data[x][r]["full", 1.0]["n_new"] for r in both], float)     # tokens in x's answer
            rng = np.random.default_rng(0)
            pt = agreement(nx, ny, lx, g)
            draws = [rng.integers(0, len(both), len(both)) for _ in range(a.n_boot)]
            boot = np.array([agreement(nx[s], ny[s], lx[s], g[s]) for s in draws])
            cis = [tuple(map(float, percentile_ci(boot[:, j]))) for j in range(4)]
            lab = ("rho", "need_x_vs_length", "need_y_vs_length", "rho_given_length")
            res["agreement"][f"{x} / {y}"] = dict(n=len(both), **{k: dict(value=float(v), ci=c)
                                                                  for k, v, c in zip(lab, pt, cis)})
            txt = [f"{v:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]" for v, c in zip(pt, cis)]
            print(f"  {x} / {y} ({len(both)} requests both answer): {txt[0]}; given {x}'s answer length {txt[3]}\n"
                  f"      need vs {x}'s answer length: {x} {txt[1]}, {y} {txt[2]}")

    print("\n=== 5. First answer token also read from the compressed cache (luck-free) ===")
    res["refeed"] = {}
    for m, p in REFEED.items():
        if not p.exists():
            continue
        rf = load([p])
        sub = [i for i in ids if i in rf]
        dsub = np.array([ref[i]["dataset"] for i in sub])
        present = [t for t in TASKS if (dsub == t).any()]
        same = np.mean([rf[i]["full", 1.0]["pred"] == data[m][i]["full", 1.0]["pred"] for i in sub])
        print(f"  {m} ({len(sub)} requests; uncompressed answers equal to the normal run: {same:.1%})")
        res["refeed"][m] = dict(n=len(sub), uncompressed_equal=float(same), curve={})
        for r in ratios:
            k = ("full", 1.0) if r >= 1 else ("snapkv", r)
            new, old = capped(rf, sub, k), capped(data[m], sub, k)
            row = {t: dict(normal=float(old[dsub == t].mean()), refeed=float(new[dsub == t].mean()),
                           **paired_diff(new[dsub == t], old[dsub == t], groups=dsub[dsub == t])) for t in present}
            res["refeed"][m]["curve"][str(r)] = row
            print(f"  {r:8.2f}  " + "   ".join(f"{t} {v['normal']:.3f} -> {v['refeed']:.3f}" for t, v in row.items()))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
