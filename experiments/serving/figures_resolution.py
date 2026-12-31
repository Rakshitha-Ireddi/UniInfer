"""Figure: score vs predicted end-to-end speedup for KV compression, lower resolution and the resolution cascade
(Qwen2.5-VL-3B, light and dark).

    python experiments/serving/figures_resolution.py   # docs/figures/serving_resolution_{light,dark}.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from common import REPO  # noqa: E402
from make_figures import THEMES, style  # noqa: E402

RES = REPO / "results" / "v0.3-serving-models" / "resolution.json"
OUT = REPO / "docs" / "figures"
CASCADE = "min-logprob -> 1024 patches, KV 100%"
LEARNED = "learned -> 1024 patches, KV 100%"
YMIN = 0.66   # 256 patches below 25% KV falls to 0.41-0.58 (resolution.txt); off the chart


def fig(theme, t, res):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160, facecolor=t["surface"], sharey=True)
    s = t["series"]
    for ax, (wl, title) in zip(axes, (("short", "Short answers"), ("long", "64 tokens per request"))):
        style(ax, t)
        w = res["workloads"][wl]
        full = w["uniform"][0]["overall"]
        ax.axhline(full, color=t["ink2"], lw=1, ls=(0, (4, 3)), zorder=2)
        ax.annotate("full model, 1024 patches", (3.3, full), textcoords="offset points", xytext=(0, 4),
                    fontsize=7.5, color=t["ink2"], ha="right")
        for k, (p, label) in enumerate(((1024, "KV compression (SnapKV), 1024 patches"),
                                        (256, "256 patches, plus SnapKV"))):
            rows = [r for r in w["uniform"] if r["patches"] == p and r["overall"] >= YMIN]
            ax.plot([r["serial_x"] for r in rows], [r["overall"] for r in rows], "-o", color=s[k], lw=2, ms=5,
                    label=label, zorder=3, markeredgecolor=t["surface"], markeredgewidth=1)
        cur = w["curve"]
        ax.plot([c["serial_x"] for c in cur], [c["overall"] for c in cur], "-", color=s[2], lw=2, zorder=4,
                label="Resolution cascade, min log-prob escalates (in sample)")
        ax.plot([c["random_serial_x"] for c in cur], [c["random"] for c in cur], "-", color=s[3], lw=2, zorder=3,
                label="Resolution cascade, random escalation (control)")
        c = w["cascades"][CASCADE]
        ax.plot([c["serial_x"]], [c["overall"]], "D", color=s[2], ms=8, zorder=5, markeredgecolor=t["surface"],
                markeredgewidth=1.5, label="Cascade, min log-prob, held out")
        c = w["cascades"][LEARNED]
        ax.plot([c["serial_x"]], [c["overall"]], "D", color=t["ink"], ms=8, zorder=5, markeredgecolor=t["surface"],
                markeredgewidth=1.5, label="Cascade, learned rule, held out")
        ax.annotate(f"learned rule, held out: {c['serial_x']:.2f}x,\n{c['diff']['diff'] * 100:+.1f} points, "
                    f"{c['escalated']:.0%} escalated", (c["serial_x"], c["overall"]),
                    xytext=(0.8, 0.735), fontsize=7.5, color=t["ink"],
                    arrowprops=dict(arrowstyle="-", color=t["ink2"], lw=0.8, shrinkB=6))
        ax.plot([c["oracle_serial_x"]], [c["oracle_overall"]], "*", color=t["ink2"], ms=11, zorder=5,
                label="Cascade, oracle escalation (headroom)")
        ax.set_xscale("log")
        ax.set_xlim(0.75, 3.4)
        ax.set_ylim(YMIN, 0.905)
        ticks = [0.8, 1, 1.25, 1.5, 2, 2.5, 3]
        ax.set_xticks(ticks, [f"{v:g}x" for v in ticks], color=t["ink2"], fontsize=8.5)
        ax.minorticks_off()
        ax.set_xlabel("Predicted end-to-end requests per second vs full model (one GPU, log scale)",
                      color=t["ink2"], fontsize=9)
        ax.set_title(title, color=t["ink"], fontsize=10.5, loc="left")
    axes[0].set_ylabel("Mean score, 450 requests (DocVQA, TextVQA, MMBench)", color=t["ink2"], fontsize=9)
    axes[1].annotate("256 patches below 25% KV: off the chart (0.41-0.58)", (1, 0), xycoords="axes fraction",
                     xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7.5, color=t["ink2"])
    h, lab = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(OUT / f"serving_resolution_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RES))
    for theme, t in THEMES.items():
        fig(theme, t, res)


if __name__ == "__main__":
    main()
