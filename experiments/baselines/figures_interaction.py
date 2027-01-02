"""Figures for `interaction.py` (light and dark):

  interaction_*.png      the interaction (extra loss of a visual-pruning + SnapKV pair over the sum of its two parts):
                         heatmaps, and against the KV tokens the pair keeps
  pairs_frontier_*.png   score vs KV memory and vs predicted end-to-end speedup: single operators and every pair

    python experiments/baselines/figures_interaction.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from common import REPO  # noqa: E402
from make_figures import THEMES, style  # noqa: E402

RES = REPO / "results" / "v0.2-baselines" / "interaction.json"
OUT = REPO / "docs" / "figures"
V_METHODS = (("uniform", "Uniform"), ("dissim", "Redundancy (dissim)"), ("attn", "FastV-style (attn)"))
RATIOS = (0.75, 0.5, 0.25)
LIM = 32   # points; the largest interaction is +31


def heatmap(theme, t, res):
    s = t["series"]
    cmap = LinearSegmentedColormap.from_list("div", [s[0], t["grid"], s[1]])
    kvr = sorted({p["kv_ratio"] for p in res["pairs"] if p["kv_method"] == "snapkv"}, reverse=True)
    fig = plt.figure(figsize=(12, 7.4), dpi=160, facecolor=t["surface"])
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 1.15), hspace=0.55, wspace=0.18)
    for j, (vm, vname) in enumerate(V_METHODS):
        ax = fig.add_subplot(gs[0, j])
        ax.set_facecolor(t["surface"])
        M = np.zeros((len(RATIOS), len(kvr)))
        sig = np.zeros(M.shape, bool)
        for p in res["pairs"]:
            if p["v_method"] == vm and p["kv_method"] == "snapkv":
                a, b = RATIOS.index(p["v_ratio"]), kvr.index(p["kv_ratio"])
                M[a, b] = p["interaction"]["diff"] * 100
                sig[a, b] = p["interaction"]["low"] > 0 or p["interaction"]["high"] < 0
        ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -LIM, LIM), aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                v = int(round(M[a, b]))
                ax.text(b, a, (f"{v:+d}" if v else "0") + ("*" if sig[a, b] else ""), ha="center", va="center",
                        fontsize=8.5, color=t["ink"], fontweight="bold" if sig[a, b] else "normal")
        ax.set_xticks(range(len(kvr)), [f"{r:.0%}" for r in kvr], color=t["ink2"], fontsize=8)
        ax.set_yticks(range(len(RATIOS)), [f"{r:.0%}" for r in RATIOS], color=t["ink2"], fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{vname} + SnapKV", color=t["ink"], fontsize=10, loc="left")
        ax.set_xlabel("SnapKV keeps", color=t["ink2"], fontsize=8.5)
        if j == 0:
            ax.set_ylabel("Visual tokens kept", color=t["ink2"], fontsize=8.5)
    ax = fig.add_subplot(gs[1, :])
    style(ax, t)
    for (vm, vname), col in zip(V_METHODS, s[1:]):
        ps = [p for p in res["pairs"] if p["v_method"] == vm and p["kv_method"] == "snapkv"]
        ax.scatter([p["kv_tokens"] for p in ps], [p["interaction"]["diff"] * 100 for p in ps], s=34, color=col,
                   edgecolors=t["surface"], linewidths=1, zorder=3, label=f"{vname} + SnapKV")
    ax.axhline(0, color=t["ink2"], lw=1, zorder=2)
    ax.axvspan(40, 70, color=t["grid"], zorder=1)
    ax.annotate("token floor of SnapKV alone\n(Finding 20: 40-70 tokens)", (55, LIM * 0.95), ha="center", va="top",
                fontsize=7.5, color=t["ink2"])
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [16, 30, 50, 100, 200, 400, 800]
    ax.set_xticks(ticks, [str(v) for v in ticks], color=t["ink2"], fontsize=8.5)
    ax.set_ylim(-5, LIM * 1.05)
    ax.set_xlabel("KV tokens the pair keeps per request (median, log scale)", color=t["ink2"], fontsize=9)
    ax.set_ylabel("Extra points lost beyond the sum", color=t["ink2"], fontsize=9)
    ax.set_title("The losses compound as the pair nears the token floor", color=t["ink"], fontsize=10.5, loc="left")
    for txt in ax.legend(frameon=False, fontsize=8, loc="upper right").get_texts():
        txt.set_color(t["ink2"])
    fig.text(0.5, 0.0, "Points lost by the pair beyond the sum of its two parts (DocVQA + TextVQA, 300 requests). "
             "Orange: the losses compound. Blue: they overlap. * 95% CI excludes 0.", ha="center", color=t["ink2"],
             fontsize=9)
    fig.savefig(OUT / f"interaction_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def frontier(theme, t, res):
    s = t["series"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160, facecolor=t["surface"], sharey=True)
    for ax, (xk, xlabel) in zip(axes, (("rel_kv", "KV memory kept per request (log scale)"),
                                       ("e2e_short", "Predicted end-to-end speedup, short answers (log scale)"))):
        style(ax, t)
        pairs = [p for p in res["pairs"] if p["kv_method"] == "snapkv"]
        ax.scatter([p[xk] for p in pairs], [p["score"] for p in pairs], s=26, facecolors="none",
                   edgecolors=t["muted"], linewidths=1.2, zorder=2, label="Visual pruning + SnapKV (every pair)")
        cur = res["snapkv_curve"]
        ax.plot([c[xk] for c in cur], [c["score"] for c in cur], "-o", color=s[0], lw=2, ms=4.5, zorder=4,
                markeredgecolor=t["surface"], label="SnapKV alone")
        for (vm, vname), col in zip(V_METHODS, s[1:]):
            rows = [{"rel_kv": 1.0, "e2e_short": 1.0, "score": res["full"]}] + [
                res["single"][f"visual:{vm}@{r:g}"] for r in RATIOS]
            ax.plot([r[xk] for r in rows], [r["score"] for r in rows], "-o", color=col, lw=2, ms=4.5, zorder=3,
                    markeredgecolor=t["surface"], label=f"{vname} alone")
        ax.set_xscale("log")
        ax.minorticks_off()
        ticks = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0] if xk == "rel_kv" else [1.0, 1.05, 1.1, 1.15]
        ax.set_xticks(ticks, [f"{v:.0%}" if xk == "rel_kv" else f"{v:g}x" for v in ticks], color=t["ink2"],
                      fontsize=8.5)
        ax.set_xlabel(xlabel, color=t["ink2"], fontsize=9)
    axes[0].set_title("Memory: SnapKV alone is the frontier", color=t["ink"], fontsize=10.5, loc="left")
    axes[1].set_title("Speed: pruning saves prefill, at a large score cost", color=t["ink"], fontsize=10.5,
                      loc="left")
    axes[0].set_ylabel("Luck-free score, DocVQA + TextVQA (300 requests)", color=t["ink2"], fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(OUT / f"pairs_frontier_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RES))
    for theme, t in THEMES.items():
        heatmap(theme, t, res)
        frontier(theme, t, res)


if __name__ == "__main__":
    main()
