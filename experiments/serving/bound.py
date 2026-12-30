"""How much of the decode-side speedup survives once encode and prefill are paid? A prediction from committed
data (CPU).

Finding 23 measured decode-only throughput D(r) in a 1 GB KV pool. Every sweep also timed each request's encode
(processor + vision encoder) and language-model prefill at batch 1 on the same GPU (RTX A5000). If one GPU does
everything and decode batches perfectly, each request costs about

    serial:      encode + prefill + 1 / D(r)
    overlapped:  prefill + 1 / D(r)        (encode moved off the critical path: another GPU, or a CPU pipeline)

GPU seconds, so end-to-end capacity is the inverse. The bound is optimistic for compression in one way (SnapKV's
own scoring time is not counted) and pessimistic in another (batched prefill would be cheaper than batch 1).
`experiments/serving/online.py` measures the real thing; this is the prediction it will be checked against.

Visual-token pruning (Qwen only, the one model with a visual sweep): prefill time comes from the sweep, and D at its
relative KV is interpolated log-log between the measured SnapKV ratios (D depends on KV tokens per request).

    python experiments/serving/bound.py      # results/v0.3-serving-models/bound.{txt,json}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "v0.3-serving-models"
MODELS = {   # name -> (sweep with timings, SnapKV ratio from Finding 23)
    "Qwen2.5-VL-3B-Instruct": (RES / "v0.2-baselines" / "oracle_sweep.jsonl", 0.25),
    "SmolVLM2-2.2B-Instruct": (RES / "v0.3-models" / "smolvlm2-2.2b.jsonl", 0.25),
    "Idefics3-8B-Llama3": (RES / "v0.3-models" / "idefics3-8b.jsonl", 0.05),
}
V_RATIO, V_METHOD = 0.5, "dissim"


def timings(path):
    """Median encode, full prefill, and (if swept) the visual-pruned prefill and its relative KV."""
    recs = [json.loads(line) for line in open(path)]
    enc = np.median([r["encode_s"] for r in recs])
    full = [next(c for c in r["configs"] if c["v_method"] == "full" and c["kv_ratio"] >= 1.0) for r in recs]
    vis = [next((c for c in r["configs"] if c["v_method"] == V_METHOD and c["v_ratio"] == V_RATIO
                 and c["kv_ratio"] >= 1.0), None) for r in recs]
    out = dict(n=len(recs), encode_s=float(enc), prefill_s=float(np.median([c["prefill_s"] for c in full])))
    if all(v is not None for v in vis):
        out["visual_prefill_s"] = float(np.median([c["prefill_s"] for c in vis]))
        out["visual_kv"] = float(np.median([v["kv_len"] / f["kv_len"] for v, f in zip(vis, full)]))
    return out


def decode_rate(ratios, r):
    """D at relative KV r: measured if swept, else log-log interpolation between the neighbouring ratios."""
    xs = sorted(float(k) for k in ratios)
    if any(abs(r - x) < 1e-9 for x in xs):
        return ratios[f"{r:g}" if f"{r:g}" in ratios else str(r)]["req_per_s"]
    ys = [ratios[f"{x:g}" if f"{x:g}" in ratios else str(x)]["req_per_s"] for x in xs]
    return float(np.exp(np.interp(np.log(r), np.log(xs), np.log(ys))))


def main():
    dec = json.load(open(OUT / "serving_models_results.json"))
    res, lines = {}, []
    lines.append("Predicted end-to-end capacity on one GPU (requests/s) and speedup over no compression")
    lines.append("decode-only: Finding 23; serial: encode + prefill + decode; overlapped: prefill + decode\n")
    for m, (sweep, kv) in MODELS.items():
        t = timings(sweep)
        cfgs = {"full": (t["prefill_s"], 1.0), "snapkv": (t["prefill_s"], kv)}
        if "visual_prefill_s" in t:
            cfgs["visual"] = (t["visual_prefill_s"], t["visual_kv"])
            cfgs["both"] = (t["visual_prefill_s"], t["visual_kv"] * kv)
        res[m] = dict(timings=t, kv_ratio=kv, workloads={})
        lines.append(f"## {m}: encode {t['encode_s']:.3f} s, prefill {t['prefill_s']:.3f} s (medians over {t['n']} "
                     "requests, batch 1)" + (f"; visual {V_RATIO:.0%}: prefill {t['visual_prefill_s']:.3f} s, "
                                             f"KV {t['visual_kv']:.0%}" if "visual_prefill_s" in t else ""))
        for w in ("long", "short"):
            ratios = dec[m]["ratios"][w]
            rows = {}
            for c, (pre, rel) in cfgs.items():
                d = decode_rate(ratios, rel)
                rows[c] = dict(relative_kv=rel, decode_rate=d, decode_s=1 / d,
                               serial=1 / (t["encode_s"] + pre + 1 / d), overlapped=1 / (pre + 1 / d),
                               interpolated=c in ("visual", "both"))
            for v in rows.values():
                for k in ("decode_rate", "serial", "overlapped"):
                    v[f"{k}_x"] = v[k] / rows["full"][k]
            res[m]["workloads"][w] = rows
            gen = dec[m]["meta"]["gen"] if w == "long" else None
            lines.append(f"  [{w}{f', {gen} tokens' if gen else ', short answers'}]  config  KV    decode s/req  "
                         "decode-only x  serial x  overlapped x")
            for c, v in rows.items():
                lines.append(f"      {c:7s} {v['relative_kv']:5.0%}   {v['decode_s']:8.4f}     "
                             f"{v['decode_rate_x']:6.2f}       {v['serial_x']:5.2f}     {v['overlapped_x']:5.2f}"
                             + ("   (D interpolated)" if v["interpolated"] else ""))
        lines.append("")
    json.dump(res, open(OUT / "bound.json", "w"), indent=2)
    txt = "\n".join(lines)
    (OUT / "bound.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
