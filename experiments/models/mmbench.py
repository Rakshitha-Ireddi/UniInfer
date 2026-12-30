"""Which MMBench abilities need the KV cache? Per-ability sensitivity under the first-token protocol (CPU).

With the default protocol MMBench cannot change (its one-letter answer comes from the prefill: Finding 20), so this
uses the `--refeed-last` sweeps, where the answer letter is read from the compressed cache. The 150 MMBench requests
are grouped into MMBench's six ability groups (its L2 level; about 7 requests per leaf category is too few).
Scores are luck-free (a compressed answer scores at most what the uncompressed one did), so "kept" is the share of
the uncompressed correct answers that stay correct. CIs: request bootstrap.

    python experiments/models/mmbench.py      # results/v0.3-models/mmbench_{analysis.txt,results.json}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results" / "v0.3-models"
RUNS = {"Qwen2.5-VL-3B": "qwen2.5-vl-3b-refeed.jsonl", "SmolVLM2-2.2B": "smolvlm2-2.2b-refeed.jsonl"}
GROUPS = {   # MMBench L2 ability -> L3 categories (Liu et al., MMBench)
    "Coarse perception": ("image_style", "image_scene", "image_emotion", "image_quality", "image_topic"),
    "Fine-grained perception, single instance": ("object_localization", "attribute_recognition",
                                                  "celebrity_recognition", "ocr"),
    "Fine-grained perception, cross instance": ("spatial_relationship", "attribute_comparison", "action_recognition"),
    "Attribute reasoning": ("physical_property_reasoning", "function_reasoning", "identity_reasoning"),
    "Relation reasoning": ("social_relation", "physical_relation", "nature_relation"),
    "Logic reasoning": ("structuralized_imagetext_understanding", "future_prediction"),
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
RATIOS = (0.25, 0.1, 0.05, 0.03)
N_BOOT = 2000


def load(path):
    """Per MMBench request: ability group, full score, and luck-free score per SnapKV ratio."""
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r["dataset"] != "mmbench":
            continue
        by = {c["kv_ratio"]: c["score"] for c in r["configs"] if c["v_method"] == "full"
              and (c["kv_ratio"] >= 1.0 or c.get("kv_method") == "snapkv")}
        rows.append((GROUP_OF[r["category"]], by[1.0], {k: min(by[k], by[1.0]) for k in RATIOS}))
    return rows


def kept(full, comp, rng):
    """Share of the uncompressed correct answers kept, with a request-bootstrap 95% CI."""
    full, comp = np.asarray(full), np.asarray(comp)
    if full.sum() == 0:
        return dict(kept=float("nan"), low=float("nan"), high=float("nan"))
    ix = rng.integers(0, len(full), (N_BOOT, len(full)))
    reps = comp[ix].sum(1) / np.maximum(full[ix].sum(1), 1e-9)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(kept=float(comp.sum() / full.sum()), low=float(lo), high=float(hi))


def main():
    out, lines = {}, []
    for m, f in RUNS.items():
        rows = load(RES / f)
        rng = np.random.default_rng(0)
        out[m] = {}
        lines.append(f"## {m} ({len(rows)} MMBench requests, answer read from the compressed cache)")
        lines.append(f"  {'ability':42s} {'n':>3s}  full   " + "  ".join(f"kept@{r:<4g}" for r in RATIOS)
                     + "   kept@5% (95% CI)")
        for g in list(GROUPS) + ["All"]:
            sel = [x for x in rows if g == "All" or x[0] == g]
            full = [x[1] for x in sel]
            res = {r: kept(full, [x[2][r] for x in sel], rng) for r in RATIOS}
            out[m][g] = dict(n=len(sel), full=float(np.mean(full)), kept={str(r): v for r, v in res.items()})
            k5 = res[0.05]
            lines.append(f"  {g:42s} {len(sel):3d}  {np.mean(full):.2f}   "
                         + "  ".join(f"{res[r]['kept']:8.0%} " for r in RATIOS)
                         + f"  [{k5['low']:.0%}, {k5['high']:.0%}]")
        lines.append("")
    json.dump(out, open(RES / "mmbench_results.json", "w"), indent=2)
    txt = "\n".join(lines)
    (RES / "mmbench_analysis.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
