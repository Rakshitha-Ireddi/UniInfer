"""Figure: decode-only speedup vs the predicted end-to-end speedup per model (light and dark).

    python experiments/serving/figures_bound.py      # docs/figures/serving_bound_{light,dark}.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle"))
from common import REPO  # noqa: E402
from make_figures import THEMES, style  # noqa: E402

RES = REPO / "results" / "v0.3-serving-models" / "bound.json"
OUT = REPO / "docs" / "figures"
NAMES = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "SmolVLM2-2.2B-Instruct": "SmolVLM2-2.2B",
         "Idefics3-8B-Llama3": "Idefics3-8B"}
BARS = (("decode_rate_x", "Decode only (measured)"),
        ("overlapped_x", "End to end, encoder off the GPU path (predicted)"),
        ("serial_x", "End to end, one GPU does everything (predicted)"))


def fig(theme, t, res):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160, facecolor=t["surface"], sharey=True)
    x = np.arange(len(res))
    w = 0.26
    for ax, (wl, title) in zip(axes, (("long", "64 tokens per request"), ("short", "Short answers"))):
        style(ax, t)
        for k, ((key, label), col) in enumerate(zip(BARS, t["series"])):
            ys = [r["workloads"][wl]["snapkv"][key] for r in res.values()]
            xs = x + (k - 1) * w
            ax.bar(xs, ys, w - 0.03, color=col, label=label, zorder=3, edgecolor=t["surface"], linewidth=1)
            for xi, yi in zip(xs, ys):
                ax.annotate(f"{yi:.1f}x", (xi, yi), textcoords="offset points", xytext=(0, 3), ha="center",
                            fontsize=7.5, color=t["ink2"])
        ax.set_yscale("log")
        ax.axhline(1.0, color=t["ink2"], lw=1, zorder=2)
        ax.set_xticks(x, [f"{NAMES[m]}\nSnapKV {r['kv_ratio']:.0%}" for m, r in res.items()], color=t["ink2"],
                      fontsize=9)
        ax.set_title(f"{title}, 1 GB KV pool", color=t["ink"], fontsize=10.5, loc="left")
    axes[0].set_ylabel("Requests per second vs no compression (log scale)", color=t["ink2"], fontsize=9.5)
    for txt in axes[0].legend(frameon=False, fontsize=8, loc="upper left").get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(OUT / f"serving_bound_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RES))
    for theme, t in THEMES.items():
        fig(theme, t, res)


if __name__ == "__main__":
    main()
