"""Encoder-side reduction: a resolution cascade, against KV compression, end to end (CPU, committed data).

Finding 25 predicted that the vision encoder caps the end-to-end gain of KV compression on Qwen2.5-VL-3B: KV
compression cannot touch the encoder, but a smaller image can. Qwen2.5-VL was swept at 256 and 1024 image patches
(`max_pixels`; Finding 20) on the same 450 requests (150 DocVQA, TextVQA, MMBench) with the SnapKV grid. Both runs
timed encode and prefill per request on the same GPU (RTX A5000, batch 1) and logged the answer's confidence.

GPU seconds per request, as in `bound.py`:

    serial:      encode + prefill + 1 / D(kv)
    overlapped:  prefill + 1 / D(kv)                (encode off the critical path)

D is the decode-only throughput of Finding 23 at the configuration's mean KV tokens per request, interpolated
log-log between the measured ratios (clamped at the smallest, 3%, and flagged). Times are means, since capacity is
1 / mean time. Scores are absolute (not luck-free), because the comparison crosses resolutions; the reference is the
full model at the default 1024 patches.

Policies:
  uniform     every request gets the same (patches, KV ratio)
  cascade     answer at 256 patches; when the answer's min token log-prob is below a threshold, answer again at
              1024 patches (paying both). The threshold is fit on half of the requests (the lowest escalation rate
              within TOL of the full model) and applied to the other half, then the halves swap.
  random      the same number of escalations, spread at random over the downscaled requests (exact
              expectation): the control
  oracle      escalate exactly the requests that 1024 patches answers better (not achievable; the headroom)

The cascade is size-aware: an image that already fits in 256 patches is the same input at 1024 patches, so that
request never escalates. This is known from the image size before anything runs.

    python experiments/serving/resolution.py   # results/v0.3-serving-models/resolution.{txt,json}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from uniinfer.stats import paired_diff

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "v0.3-serving-models"
MODEL = "Qwen2.5-VL-3B-Instruct"
# 1024-patch timings come from v0.2-baselines (the run bound.py uses); v0.3-scale timed the same requests about 2x
# slower on a busier GPU, so it supplies scores only
SCORES = {1024: RES / "v0.3-scale" / "oracle_sweep.jsonl", 256: RES / "v0.3-models" / "qwen2.5-vl-3b-px256.jsonl"}
TIMES = {1024: RES / "v0.2-baselines" / "oracle_sweep.jsonl", 256: SCORES[256]}
TASKS = ("docvqa", "textvqa", "mmbench")
KV = (1.0, 0.5, 0.25, 0.15, 0.1, 0.05)
SIGNAL = "ans_min_logprob"
# free after the 256-patch attempt (Finding 24's set), plus the downscale factor, known from the image size
FEATURES = ("first_prob", "first_margin", "first_entropy", "ans_mean_logprob", "ans_min_logprob", "ans_sum_logprob",
            "n_new")
TOL = 0.01
RATES = np.round(np.arange(0, 1.0001, 0.05), 2)


def load(path):
    return {(r := json.loads(line))["id"]: r for line in open(path)}


def snapkv(rec, kv):
    return next(c for c in rec["configs"] if c["v_method"] == "full" and c["kv_method"] == "snapkv"
                and abs(c["kv_ratio"] - kv) < 1e-9)


def decode_rate(ratios, prompt_tokens, kv_tokens):
    """D at a mean of kv_tokens per request, interpolated log-log over the measured KV tokens; and if clamped."""
    xs = sorted(float(k) for k in ratios)
    ys = [next(v for k, v in ratios.items() if float(k) == x)["req_per_s"] for x in xs]
    tok = np.log(np.array(xs) * prompt_tokens)
    q = np.log(max(kv_tokens, xs[0] * prompt_tokens))
    return float(np.exp(np.interp(q, tok, np.log(ys)))), bool(kv_tokens < xs[0] * prompt_tokens)


def build():
    """Per request and config: score, KV length, the low-resolution answer's signal, and per-resolution timings."""
    sc = {p: load(f) for p, f in SCORES.items()}
    tm = {p: load(f) for p, f in TIMES.items()}
    ids = sorted(set.intersection(*(set(d) for d in (*sc.values(), *tm.values()))))
    ids = [i for i in ids if sc[1024][i]["dataset"] in TASKS]
    task = np.array([sc[1024][i]["dataset"] for i in ids])
    cfgs = [(p, kv) for p in (1024, 256) for kv in KV]
    S = np.array([[snapkv(sc[p][i], kv)["score"] for (p, kv) in cfgs] for i in ids])
    L = np.array([[snapkv(sc[p][i], kv)["kv_len"] for (p, kv) in cfgs] for i in ids], float)
    sig = np.array([snapkv(sc[256][i], 1.0)[SIGNAL] for i in ids])
    n_vis = {p: np.array([sc[p][i]["n_vis"] for i in ids]) for p in SCORES}
    X = np.column_stack([[snapkv(sc[256][i], 1.0)[f] for i in ids] for f in FEATURES]
                        + [np.log(n_vis[1024] / n_vis[256])] + [task == t for t in TASKS]).astype(float)
    enc = {p: np.array([tm[p][i]["encode_s"] for i in ids]) for p in TIMES}
    pre = {p: np.array([next(c for c in tm[p][i]["configs"] if c["v_method"] == "full" and c["kv_ratio"] >= 1.0)
                        ["prefill_s"] for i in ids]) for p in TIMES}
    return dict(ids=ids, task=task, cfgs=cfgs, S=S, L=L, sig=sig, X=X, n_vis=n_vis, enc=enc, pre=pre)


def escalate_at(sig, rate):
    """Boolean mask: the `rate` share of requests with the lowest signal (ties broken by order)."""
    k = int(round(rate * len(sig)))
    m = np.zeros(len(sig), bool)
    m[np.argsort(sig, kind="stable")[:k]] = True
    return m & np.isfinite(sig)


def learned_rank(X, lo, hi, allowed):
    """A ranking fit on some requests: lower = escalate first. Logistic regression for P(1024 patches answers
    better), trained on the allowed (downscaled) requests of the fitting half."""
    def rank(fit):
        f = fit[allowed[fit]]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[f], hi[f] > lo[f])
        return np.where(allowed, -model.predict_proba(X)[:, 1], np.inf)
    return rank


def cascade_crossfit(lo, hi, rank, task, ref):
    """Fit the ranking (`rank(fit_idx)` -> signal for every request) and the threshold on one half (stratified by
    task), apply them to the other; returns held-out score, escalation mask and the two thresholds."""
    folds = [np.concatenate([np.flatnonzero(task == t)[k::2] for t in TASKS]) for k in (0, 1)]
    score, esc, thr = np.empty(len(task)), np.zeros(len(task), bool), []
    for k in (0, 1):
        fit, ev = folds[k], folds[1 - k]
        sig = rank(fit)
        target = ref[fit].mean() - TOL
        t_fit = np.inf
        for r in RATES:
            m = escalate_at(sig[fit], r)
            if np.where(m, hi[fit], lo[fit]).mean() >= target:
                t_fit = np.sort(sig[fit])[int(round(r * len(fit))) - 1] if r > 0 else -np.inf
                break
        e = (sig[ev] <= t_fit) & np.isfinite(sig[ev])
        score[ev], esc[ev] = np.where(e, hi[ev], lo[ev]), e
        thr.append(float(t_fit))
    return score, esc, thr


def main():
    d = build()
    task, cfgs, S, L, sig, enc, pre = (d[k] for k in ("task", "cfgs", "S", "L", "sig", "enc", "pre"))
    dec = json.load(open(OUT / "serving_models_results.json"))[MODEL]
    prompt = dec["meta"]["prompt_tokens_mean"]
    n, full, low = len(task), cfgs.index((1024, 1.0)), cfgs.index((256, 1.0))
    mm = task == "mmbench"
    for j, (p, _kv) in enumerate(cfgs):   # MMBench: score at full KV (see the note printed below)
        S[mm, j] = S[mm, cfgs.index((p, 1.0))]
    changed = d["n_vis"][1024] != d["n_vis"][256]
    # size-aware: a request whose image fits in 256 patches gets the same input at 1024, so it never escalates
    # (known from the image size before encoding)
    sig = np.where(changed, sig, np.inf)
    ranks = {"min-logprob": lambda fit: sig,
             "learned": learned_rank(d["X"], S[:, low], S[:, full], changed)}
    res = dict(n=n, signal=SIGNAL, features=list(FEATURES) + ["log downscale"] + list(TASKS), tol=TOL, tasks={},
               workloads={})
    lines = [f"Qwen2.5-VL-3B, {n} requests: image resolution (256 vs 1024 patches) against KV compression, end to "
             "end on one GPU",
             "score: absolute, mean over requests; time: mean GPU seconds per request (serial = encode + prefill + "
             "decode, overlapped = prefill + decode)\n",
             "  task      image patches (median) 1024 -> 256   requests downscaled   encode s 1024 -> 256   "
             "prefill s 1024 -> 256   score 1024 -> 256"]
    for t in TASKS:
        m = task == t
        row = dict(n=int(m.sum()), patches_1024=float(np.median(d["n_vis"][1024][m])),
                   patches_256=float(np.median(d["n_vis"][256][m])), downscaled=float(changed[m].mean()),
                   encode_1024=float(enc[1024][m].mean()), encode_256=float(enc[256][m].mean()),
                   prefill_1024=float(pre[1024][m].mean()), prefill_256=float(pre[256][m].mean()),
                   score_1024=float(S[m, full].mean()), score_256=float(S[m, low].mean()),
                   right_at_both=float(((S[m, full] > 0.5) & (S[m, low] > 0.5)).mean()),
                   right_at_1024_only=float(((S[m, full] > 0.5) & (S[m, low] <= 0.5)).mean()))
        res["tasks"][t] = row
        lines.append(f"  {t:8s}  {row['patches_1024']:6.0f} -> {row['patches_256']:4.0f}               "
                     f"{row['downscaled']:5.0%}               {row['encode_1024']:.3f} -> {row['encode_256']:.3f}"
                     f"         {row['prefill_1024']:.3f} -> {row['prefill_256']:.3f}          "
                     f"{row['score_1024']:.3f} -> {row['score_256']:.3f}")
    lines.append("  MMBench images are already small, so its answers are scored at full KV in every config below: "
                 "its one-letter answer is read from the prefill, so the KV ratio cannot change it here (Finding 26 "
                 "re-reads it from the compressed cache)\n")

    for w in ("long", "short"):
        ratios = dec["ratios"][w]
        dsec, clamp = [], []
        for j in range(len(cfgs)):
            r, c = decode_rate(ratios, prompt, L[:, j].mean())
            dsec.append(1 / r)
            clamp.append(c)
        T = {"serial": np.stack([enc[p] + pre[p] + dsec[j] for j, (p, kv) in enumerate(cfgs)], 1),
             "overlapped": np.stack([pre[p] + dsec[j] for j, (p, kv) in enumerate(cfgs)], 1)}
        gen = f"{dec['meta']['gen']} tokens" if w == "long" else "short answers"
        lines.append(f"## [{w}, {gen}]  uniform configs (KV tok: mean per request)")
        lines.append("  patches   KV   KV tok    " + "  ".join(f"{t:>7s}" for t in TASKS)
                     + "   overall  diff vs full [95% CI]       serial x  overlapped x")
        rows = []
        for j, (p, kv) in enumerate(cfgs):
            pdiff = paired_diff(S[:, j], S[:, full], groups=task)
            r = dict(patches=p, kv_ratio=kv, kv_tokens=float(L[:, j].mean()), decode_s=dsec[j],
                     decode_clamped=clamp[j], tasks={t: float(S[task == t, j].mean()) for t in TASKS},
                     overall=float(S[:, j].mean()), diff=pdiff,
                     **{f"{m}_s": float(T[m][:, j].mean()) for m in T},
                     **{f"{m}_x": float(T[m][:, full].mean() / T[m][:, j].mean()) for m in T})
            rows.append(r)
            lines.append(f"  {p:6d}  {kv:4.0%}  {r['kv_tokens']:6.0f}   "
                         + "  ".join(f"{r['tasks'][t]:7.3f}" for t in TASKS)
                         + f"   {r['overall']:7.3f}  {pdiff['diff']:+.3f} [{pdiff['low']:+.3f}, {pdiff['high']:+.3f}]"
                         f"   {r['serial_x']:7.2f}   {r['overlapped_x']:7.2f}" + ("   (D clamped)" if clamp[j] else ""))
        res["workloads"][w] = dict(uniform=rows, cascades={})

        lines.append("  resolution cascade: 256 patches first, escalate to 1024 when the rule says so (size-aware; "
                     f"rule and threshold fit on half, within {TOL:.0%} of full; scored on the other half)")
        lines.append("  rule -> escalated to              escalated   overall  diff vs full [95% CI]    "
                     "vs random [95% CI]   P(<= random)  serial x  overlapped x")
        for rule, hk in (("min-logprob", 1.0), ("learned", 1.0), ("min-logprob", 0.25)):
            hi_j = cfgs.index((1024, hk))
            lo_s, hi_s = S[:, low], S[:, hi_j]
            score, esc, thr = cascade_crossfit(lo_s, hi_s, ranks[rule], task, S[:, full])
            rate = esc.mean()
            p_c = changed * esc.sum() / changed.sum()   # random among the downscaled requests, same count
            rand = (1 - p_c) * lo_s + p_c * hi_s
            oracle = np.maximum(lo_s, hi_s)
            o_esc = hi_s > lo_s
            cost = {m: T[m][:, low] + esc * T[m][:, hi_j] for m in T}
            r_cost = {m: T[m][:, low] + p_c * T[m][:, hi_j] for m in T}
            o_cost = {m: T[m][:, low] + o_esc * T[m][:, hi_j] for m in T}
            vs_full, vs_rand = paired_diff(score, S[:, full], groups=task), paired_diff(score, rand, groups=task)
            name = f"{rule} -> 1024 patches, KV {hk:.0%}"
            c = dict(rule=rule, escalate_to=[1024, hk], thresholds=thr, escalated=float(rate),
                     escalated_by_task={t: float(esc[task == t].mean()) for t in TASKS},
                     overall=float(score.mean()), diff=vs_full, vs_random=vs_rand,
                     random_overall=float(rand.mean()), oracle_overall=float(oracle.mean()),
                     oracle_escalated=float(o_esc.mean()),
                     **{f"{m}_x": float(T[m][:, full].mean() / cost[m].mean()) for m in T},
                     **{f"random_{m}_x": float(T[m][:, full].mean() / r_cost[m].mean()) for m in T},
                     **{f"oracle_{m}_x": float(T[m][:, full].mean() / o_cost[m].mean()) for m in T})
            res["workloads"][w]["cascades"][name] = c
            lines.append(f"  {name:32s}  {rate:6.0%}     {c['overall']:7.3f}  {vs_full['diff']:+.3f} "
                         f"[{vs_full['low']:+.3f}, {vs_full['high']:+.3f}]   {vs_rand['diff']:+.3f} "
                         f"[{vs_rand['low']:+.3f}, {vs_rand['high']:+.3f}]     {vs_rand['p_le_0']:.3f}      "
                         f"{c['serial_x']:5.2f}     {c['overlapped_x']:5.2f}")
            lines.append("      by task escalated: " + ", ".join(f"{t} {esc[task == t].mean():.0%}" for t in TASKS)
                         + f";  oracle: escalates {o_esc.mean():.0%}, overall {oracle.mean():.3f}, serial x "
                         f"{c['oracle_serial_x']:.2f}")
        # the whole trade-off curve (in-sample, for the figure): escalation rate -> score and serial speedup
        hi_s = S[:, full]
        curve = []
        for r in RATES[RATES <= changed.mean() + 1e-9]:
            m = escalate_at(sig, r)
            p_c = changed * m.sum() / changed.sum()
            curve.append(dict(rate=float(r), overall=float(np.where(m, hi_s, S[:, low]).mean()),
                              random=float(((1 - p_c) * S[:, low] + p_c * hi_s).mean()),
                              **{f"{k}_x": float(T[k][:, full].mean() / (T[k][:, low] + m * T[k][:, full]).mean())
                                 for k in T},
                              **{f"random_{k}_x": float(T[k][:, full].mean()
                                                        / (T[k][:, low] + p_c * T[k][:, full]).mean()) for k in T}))
        res["workloads"][w]["curve"] = curve
        lines.append("")
    res["configs"] = [list(c) for c in cfgs]
    json.dump(res, open(OUT / "resolution.json", "w"), indent=2)
    txt = "\n".join(lines)
    (OUT / "resolution.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
