"""Figure: score vs throughput per model in the same KV memory (light and dark).

    python experiments/serving/figures_models.py      # docs/figures/serving_models_{light,dark}.png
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

RES = REPO / "results" / "v0.3-serving-models" / "serving_models_results.json"
OUT = REPO / "docs" / "figures"
NAMES = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "SmolVLM2-2.2B-Instruct": "SmolVLM2-2.2B",
         "Idefics3-8B-Llama3": "Idefics3-8B"}


def fig(theme, t, res):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160, facecolor=t["surface"])
    meta = next(iter(res.values()))["meta"]
    for ax, w, title in ((axes[0], "long", f"{meta['gen']} tokens per request"), (axes[1], "short", "Short answers")):
        style(ax, t)
        for (m, r), col in zip(res.items(), t["series"]):
            rows = sorted(r["ratios"][w].items(), key=lambda kv: -float(kv[0]))
            x = [v["req_per_s"] for _, v in rows]
            y = [v["score"] for _, v in rows]
            ax.plot(x, y, color=col, lw=2, marker="o", ms=5, mec=t["surface"], mew=1.1, label=NAMES.get(m, m), zorder=3)
            for (k, _), xi, yi in zip(rows, x, y):
                ax.annotate(f"{float(k):.0%}", (xi, yi), textcoords="offset points", xytext=(4, 5), fontsize=7.5,
                            color=t["ink2"])
        ax.set_xscale("log")
        ax.set_xlabel("Requests per second, decode side (log scale)", color=t["ink2"], fontsize=9.5)
        ax.set_title(f"{title}, {meta['pool_mb']} MB KV pool", color=t["ink"], fontsize=10.5, loc="left")
    axes[0].set_ylabel("Score", color=t["ink2"], fontsize=10)
    for txt in axes[0].legend(frameon=False, fontsize=8.5, loc="lower left").get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(OUT / f"serving_models_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RES))
    for theme, t in THEMES.items():
        fig(theme, t, res)


if __name__ == "__main__":
    main()
