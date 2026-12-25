"""Learned stopping rule (CPU): does combining confidence signals choose better requests to escalate than the
answer's minimum log-prob alone?

The plan (plan.json) fixes, per task and budget, the stages r1 -> r2 and a threshold on one signal. Here the stages
stay fixed and only WHO escalates changes, so any difference is the stopping rule's. Every signal used is free
after the cheap attempt: the stage-1 answer's log-prob statistics and length, the first token's probability,
margin and entropy, the prompt length, the number of image tokens, and the task.

  * min-logprob   the plan's rule
  * learned       P(escalating helps) from a classifier (label: score at r2 > score at r1), chosen by request-
                  grouped CV on the training requests between logistic regression and gradient boosting
  * random        the same stages, a random subset of the same size per task (exact expectation)

Protocol A (deployable): model and per-task thresholds are fit on the 450 v0.2 requests, thresholds matched to the
plan's escalation rate there; evaluated on the 1050 held-out scale-sweep requests.
Protocol B (more training data): 5-fold request-grouped CV inside the held-out requests.
Protocol C (diagnostic): on the held-out requests, both rankings at the SAME escalation rate, swept 0-60%.

    python experiments/escalation/stopping.py > results/v0.3-escalation/stopping.txt   # also stopping.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from common import REPO, load_sweep  # noqa: E402
from transfer import kv_cols  # noqa: E402

from uniinfer.stats import paired_diff  # noqa: E402

RES = REPO / "results"
OUT = RES / "v0.3-escalation"
CFG_FEATS = ("ans_min_logprob", "ans_mean_logprob", "ans_sum_logprob", "n_new", "first_prob", "first_margin",
             "first_entropy")
RATES = np.round(np.arange(0.0, 0.61, 0.05), 2)


def models():
    return {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                               min_samples_leaf=20, random_state=0)}


class Data:
    """One sweep restricted to the plan's tasks: scores at r1/r2, the min-logprob signal and the features."""

    def __init__(self, path, entry, tasks, exclude=None):
        recs, _, S, _, ds = load_sweep(path)
        keep = np.array([r["dataset"] in tasks and (exclude is None or r["id"] not in exclude) for r in recs])
        self.recs = [r for r, k in zip(recs, keep) if k]
        S, self.ds = S[keep], ds[keep]
        col, rows = kv_cols(self.recs), np.arange(len(self.recs))
        t = [entry["tasks"][d] for d in self.ds]
        j1 = np.array([col[x["r1"]] for x in t])
        j2 = np.array([col[x["r2"] if x["r2"] is not None else x["r1"]] for x in t])
        self.s1, self.s2 = S[rows, j1], S[rows, j2]
        self.can = np.array([x["r2"] is not None for x in t])           # tasks the plan escalates at all
        self.thr = np.array([x["threshold"] if x["threshold"] is not None else -np.inf for x in t])
        c1 = [r["configs"][j] for r, j in zip(self.recs, j1)]
        self.qmin = np.array([c["ans_min_logprob"] for c in c1])
        task_oh = np.array([[d == u for u in tasks] for d in self.ds], float)
        base = np.array([[c[f] for f in CFG_FEATS] + [np.log(r["seq_len"]), np.log1p(r["n_vis"])]
                         for c, r in zip(c1, self.recs)], float)
        self.X = np.hstack([base, task_oh, task_oh * base[:, :1]])     # task x min log-prob: per-task slopes
        self.y = (self.s2 > self.s1).astype(int)

    def score(self, esc):
        return np.where(esc & self.can, self.s2, self.s1)

    def random(self, esc):
        """Exact expectation of escalating a random subset of the same size per task."""
        p = np.zeros(len(esc))
        for d in np.unique(self.ds):
            m = self.ds == d
            p[m] = (esc & self.can)[m].mean()
        return (1 - p) * self.s1 + p * self.s2


def fit(make, X, y):
    return make().fit(X, y)


def choose_model(tr, seed=0):
    """Request-grouped 5-fold CV AUROC on the training requests (rows are requests)."""
    m = tr.can
    out = {}
    for name, make in models().items():
        p = np.zeros(m.sum())
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr.X[m], tr.y[m]):
            p[b] = fit(make, tr.X[m][a], tr.y[m][a]).predict_proba(tr.X[m][b])[:, 1]
        out[name] = float(roc_auc_score(tr.y[m], p))
    return max(out, key=out.get), out


def thresholds_at_rate(p, ds, can, rates):
    """Per-task threshold on p that escalates `rates[task]` of that task's requests (highest p first)."""
    thr = {}
    for d, q in rates.items():
        m = (ds == d) & can
        thr[d] = np.inf if q <= 0 or not m.any() else float(np.quantile(p[m], 1 - q))
    return thr


def top_rate(rank, ds, can, q):
    """Escalate the fraction q of each escalating task with the highest `rank` (diagnostic, uses test ranks)."""
    esc = np.zeros(len(rank), bool)
    for d in np.unique(ds):
        ix = np.where((ds == d) & can)[0]
        k = int(round(q * len(ix)))
        if k:
            esc[ix[np.argsort(-rank[ix])[:k]]] = True
    return esc


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(OUT / "merged_sweep.jsonl"))
    ap.add_argument("--test", default=str(RES / "v0.3-scale" / "oracle_sweep.jsonl"))
    ap.add_argument("--exclude", default=str(RES / "v0.2-baselines" / "oracle_sweep.jsonl"))
    ap.add_argument("--plan", default=str(OUT / "plan.json"))
    ap.add_argument("--out", default=str(OUT / "stopping.json"))
    a = ap.parse_args()
    if not Path(a.train).exists():
        raise SystemExit("run experiments/escalation/plan.py first (it writes the merged v0.2 sweep)")
    plan = json.load(open(a.plan))
    seen = {json.loads(line)["id"] for line in open(a.exclude)}
    out = {"features": list(CFG_FEATS) + ["log seq_len", "log1p n_vis", "task", "task x ans_min_logprob"],
           "budgets": {}}
    for B, entry in plan["budgets"].items():
        tasks = sorted(entry["tasks"])
        tr, te = Data(a.train, entry, tasks), Data(a.test, entry, tasks, exclude=seen)
        print(f"=== budget {float(B) * 100:g}%  (train {len(tr.ds)} v0.2 requests, test {len(te.ds)} held-out) ===")
        best, cv = choose_model(tr)
        print("  model choice by train CV AUROC (label: escalating helps): "
              + ", ".join(f"{k} {v:.3f}" for k, v in cv.items()) + f" -> {best}")
        clf = fit(models()[best], tr.X[tr.can], tr.y[tr.can])
        p_tr, p_te = clf.predict_proba(tr.X)[:, 1], clf.predict_proba(te.X)[:, 1]
        if best == "logistic":                     # standardized coefficients: which signals carry the weight
            names = list(CFG_FEATS) + ["log seq_len", "log1p n_vis"] + [f"task={t}" for t in tasks] + \
                    [f"{t} x ans_min_logprob" for t in tasks]
            coef = clf[-1].coef_[0]
            top = sorted(zip(names, coef), key=lambda kv: -abs(kv[1]))
            top = [(n, c) for n, c in top if np.isfinite(c) and abs(c) > 1e-9][:6]
            print("  largest standardized coefficients: " + ", ".join(f"{n} {c:+.2f}" for n, c in top))

        # A: deployable thresholds, rate-matched to the plan on the training requests
        plan_tr = (tr.qmin < tr.thr) & tr.can
        rates = {d: float(plan_tr[tr.ds == d].mean()) for d in tasks}
        thr = thresholds_at_rate(p_tr, tr.ds, tr.can, rates)
        esc_l = np.array([p >= thr[d] for p, d in zip(p_te, te.ds)]) & te.can
        esc_m = (te.qmin < te.thr) & te.can
        sc = dict(minlogprob=te.score(esc_m), learned=te.score(esc_l), random_min=te.random(esc_m),
                  random_learned=te.random(esc_l))
        m = te.can
        res = dict(model=best, cv_auroc=cv, train_rates=rates, coefficients=dict(top) if best == "logistic" else None,
                   auroc_test={"min-logprob": auroc(te.y[m], -te.qmin[m]), "learned": auroc(te.y[m], p_te[m])},
                   static_r1=float(te.s1.mean()),
                   escalation_rate={"min-logprob": float(esc_m.mean()), "learned": float(esc_l.mean())},
                   score={k: float(v.mean()) for k, v in sc.items()}, paired={})
        print(f"  test AUROC (escalating helps): min-logprob {res['auroc_test']['min-logprob']:.3f}, "
              f"learned {res['auroc_test']['learned']:.3f}")
        print("  A. fit on v0.2, thresholds rate-matched there; held-out score (escalated share of all requests):")
        print(f"     r1 only {te.s1.mean():.3f} | min-logprob {sc['minlogprob'].mean():.3f} ({esc_m.mean():.1%}) | "
              f"learned {sc['learned'].mean():.3f} ({esc_l.mean():.1%})")
        print(f"     random at the same rates: {sc['random_min'].mean():.3f} / {sc['random_learned'].mean():.3f}")
        for title, x, y in (("learned - min-logprob", sc["learned"], sc["minlogprob"]),
                            ("learned - random (its rate)", sc["learned"], sc["random_learned"]),
                            ("min-logprob - random (its rate)", sc["minlogprob"], sc["random_min"])):
            d = paired_diff(x, y, groups=te.ds)
            res["paired"][title] = d
            print(f"     {title:32s} {d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]  P(<=0)={d['p_le_0']:.3f}")

        # B: 5-fold CV inside the held-out requests (more training data, same model family)
        p_cv = np.zeros(len(te.ds))
        esc_cv = np.zeros(len(te.ds), bool)
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=1).split(te.X, te.ds):
            tr_m = np.zeros(len(te.ds), bool)
            tr_m[a_] = True
            c = fit(models()[best], te.X[tr_m & te.can], te.y[tr_m & te.can])
            p_cv[b_] = c.predict_proba(te.X[b_])[:, 1]
            p_fit = c.predict_proba(te.X[a_])[:, 1]
            rates_k = {d: float(((te.qmin < te.thr) & te.can)[a_][te.ds[a_] == d].mean()) for d in tasks}
            thr_k = thresholds_at_rate(p_fit, te.ds[a_], te.can[a_], rates_k)
            esc_cv[b_] = np.array([p >= thr_k[d] for p, d in zip(p_cv[b_], te.ds[b_])]) & te.can[b_]
        s_cv = te.score(esc_cv)
        d_b = paired_diff(s_cv, sc["minlogprob"], groups=te.ds)
        d_br = paired_diff(s_cv, te.random(esc_cv), groups=te.ds)
        res["cv_heldout"] = dict(auroc=auroc(te.y[m], p_cv[m]), escalation_rate=float(esc_cv.mean()),
                                 score=float(s_cv.mean()), minus_minlogprob=d_b, minus_random=d_br)
        print(f"  B. 5-fold CV inside the held-out requests: AUROC {res['cv_heldout']['auroc']:.3f}, score "
              f"{s_cv.mean():.3f} ({esc_cv.mean():.1%} escalated); - min-logprob {d_b['diff']:+.3f} "
              f"[{d_b['low']:+.3f}, {d_b['high']:+.3f}]; - random {d_br['diff']:+.3f} [{d_br['low']:+.3f}, "
              f"{d_br['high']:+.3f}]")

        # C: matched escalation rate (diagnostic: per-task top-q by each ranking on the held-out requests)
        curve = []
        for q in RATES:
            e_m, e_l, e_c = (top_rate(r, te.ds, te.can, q) for r in (-te.qmin, p_te, p_cv))
            curve.append(dict(rate=float(q), minlogprob=float(te.score(e_m).mean()),
                              learned=float(te.score(e_l).mean()), learned_cv=float(te.score(e_c).mean()),
                              random=float(te.random(e_m).mean())))
        res["matched_rate"] = curve
        print("  C. matched rate, share escalated within TextVQA/DocVQA:  rate  min-logprob  learned  learned(CV)"
              "  random")
        for c in curve:
            print(f"     {c['rate']:4.0%}   {c['minlogprob']:.3f}      {c['learned']:.3f}    {c['learned_cv']:.3f}"
                  f"       {c['random']:.3f}")
        print()
        out["budgets"][B] = res
    json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
