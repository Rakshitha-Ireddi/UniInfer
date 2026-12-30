"""Figure: share of MMBench correct answers kept at 5% KV per ability, first token from the compressed cache.

    python experiments/models/figures_mmbench.py      # docs/figures/mmbench_abilities_{light,dark}.png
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

RES = REPO / "results" / "v0.3-models" / "mmbench_results.json"
OUT = REPO / "docs" / "figures"
RATIO = "0.05"


def fig(theme, t, res):
    groups = list(next(iter(res.values())))
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160, facecolor=t["surface"])
    style(ax, t)
    y = np.arange(len(groups))[::-1]
    h = 0.36
    for k, ((m, r), col) in enumerate(zip(res.items(), t["series"])):
        ys = y + (0.5 - k) * h
        v = [r[g]["kept"][RATIO] for g in groups]
        x = [e["kept"] for e in v]
        err = np.array([[e["kept"] - e["low"] for e in v], [e["high"] - e["kept"] for e in v]])
        ax.barh(ys, x, h - 0.04, color=col, label=m, zorder=3, edgecolor=t["surface"], linewidth=1)
        ax.errorbar(x, ys, xerr=err, fmt="none", ecolor=t["ink2"], elinewidth=1, capsize=2, zorder=4)
    ax.set_yticks(y, [f"{g} (n={res[next(iter(res))][g]['n']})" for g in groups], color=t["ink2"], fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Uncompressed correct answers still correct at 5% KV (95% CI)", color=t["ink2"], fontsize=9.5)
    ax.set_title("MMBench per ability, answer letter read from the SnapKV cache", color=t["ink"], fontsize=10.5,
                 loc="left")
    leg = ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.14))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(OUT / f"mmbench_abilities_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RES))
    for theme, t in THEMES.items():
        fig(theme, t, res)


if __name__ == "__main__":
    main()
