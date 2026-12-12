"""Figure: SnapKV's cliff per model, and MMBench under the two protocols (light and dark).

    python experiments/models/figures.py          # docs/figures/models_{light,dark}.png
"""
from __future__ import annotations

import argparse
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


def panel(ax, t, title):
    style(ax, t)
    ax.set_xscale("log")
    ax.set_xticks([0.02, 0.03, 0.05, 0.1, 0.25, 1.0])
    ax.set_xticklabels(["2%", "3%", "5%", "10%", "25%", "100%"])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("KV cache kept by SnapKV (log scale)", color=t["ink2"], fontsize=9.5)
    ax.set_title(title, color=t["ink"], fontsize=10.5, loc="left")


def fig_models(theme, t, res, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=160, facecolor=t["surface"])
    for ax, task, title in ((axes[0], "docvqa", "DocVQA"), (axes[1], "textvqa", "TextVQA")):
        panel(ax, t, title)
        for (m, r), col in zip(res["models"].items(), t["series"]):
            pts = sorted((float(k), v[task] / r["uncompressed"][task]) for k, v in r["curve"].items())
            ax.plot(*zip(*pts), color=col, lw=2, marker="o", ms=4.5, mec=t["surface"], mew=1.1, label=m, zorder=3)
    axes[0].set_ylabel("Share of the uncompressed score kept", color=t["ink2"], fontsize=10)
    panel(axes[2], t, "MMBench: where the first token is read from")
    for (m, r), col in zip(res["refeed"].items(), t["series"]):
        full = r["curve"]["1.0"]["mmbench"]["normal"]
        for key, ls, lab in (("normal", ":", "from prefill (usual)"), ("refeed", "-", "from compressed cache")):
            pts = sorted((float(k), v["mmbench"][key] / full) for k, v in r["curve"].items())
            ax = axes[2]
            ax.plot(*zip(*pts), color=col, lw=2, ls=ls, marker="o" if key == "refeed" else None, ms=4.5,
                    mec=t["surface"], mew=1.1, label=f"{m}, {lab}", zorder=3)
    for ax in (axes[0], axes[2]):
        for txt in ax.legend(frameon=False, fontsize=8.5, loc="lower left").get_texts():
            txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(out / f"models_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results" / "v0.3-models" / "models_results.json"))
    ap.add_argument("--out", default=str(REPO / "docs" / "figures"))
    a = ap.parse_args()
    res = json.load(open(a.results, encoding="utf-8"))
    for theme, t in THEMES.items():
        fig_models(theme, t, res, Path(a.out))


if __name__ == "__main__":
    main()
