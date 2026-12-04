"""Figure for the serving benchmark (light and dark): throughput vs answer score under a fixed KV pool.

    python experiments/serving/figures.py      # docs/figures/serving_{light,dark}.png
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

RES = REPO / "results" / "v0.3-serving"
OUT = REPO / "docs" / "figures"


def fig(theme, t, res):
    meta, runs = res["meta"], res["runs"]
    cap = min(int(k.split("|")[1]) for k in runs)
    mb = cap * meta["kv_bytes_per_token"] / 2**20
    f, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, facecolor=t["surface"], sharey=True)
    for ax, w, title in ((axes[0], "long", f"{meta['gen']} tokens per request"),
                         (axes[1], "short", "Natural short answers")):
        style(ax, t)
        R = {p: runs[f"{w}|{cap}|{p}"] for p in meta["policies"]}
        st = sorted((r["req_per_s"], r["score"], p) for p, r in R.items() if p == "full" or p.startswith("static"))
        ax.plot([x for x, _, _ in st], [y for _, y, _ in st], color=t["ink2"], lw=1.8, marker="o", ms=6,
                mec=t["surface"], mew=1.2, zorder=3, label="Same SnapKV ratio for everyone")
        for x, y, p in st:
            lab = "uncompressed" if p == "full" else f"{float(p.split('@')[1]) * 100:g}%"
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8,
                        color=t["ink2"])
        for key, label, col, mk in (("task-aware@", "Ratio per task", t["series"][2], "s"),
                                    ("cascade@", "Cascade (retry when unsure)", t["series"][1], "v"),
                                    ("cascade-early@", "Cascade, doomed attempts stopped early", t["series"][0], "^")):
            pts = [(r["req_per_s"], r["score"]) for p, r in R.items() if p.startswith(key)]
            ax.scatter(*zip(*pts), color=col, marker=mk, s=52, edgecolors=t["surface"], linewidths=1, zorder=4,
                       label=label)
        ax.set_xlim(left=0)
        ax.set_ylim(top=max(y for _, y, _ in st) + 0.015)
        ax.set_title(title, color=t["ink"], fontsize=10.5, loc="left")
        ax.set_xlabel("Requests per second (decode side)", color=t["ink2"], fontsize=9.5)
    axes[0].set_ylabel("Answer score (axis does not start at 0)", color=t["ink2"], fontsize=9.5)
    f.suptitle(f"One {mb:.0f} MB KV pool shared by all requests: up and to the right is better", color=t["ink"],
               fontsize=11, x=0.01, ha="left")
    h, lab = axes[0].get_legend_handles_labels()
    leg = f.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    f.tight_layout()
    f.savefig(OUT / f"serving_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(f)


def main():
    res = json.load(open(RES / "serving_results.json"))
    for theme, t in THEMES.items():
        fig(theme, t, res)
    print("wrote", sorted(p.name for p in OUT.glob("serving_*.png")))


if __name__ == "__main__":
    main()
