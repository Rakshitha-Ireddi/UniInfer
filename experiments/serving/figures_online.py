"""Figure: p90 time to first token vs offered load, per model and configuration (light and dark).

    python experiments/serving/figures_online.py      # docs/figures/serving_online_{light,dark}.png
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

RES = REPO / "results" / "v0.3-online" / "online_results.json"
OUT = REPO / "docs" / "figures"
NAMES = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "SmolVLM2-2.2B-Instruct": "SmolVLM2-2.2B",
         "Idefics3-8B-Llama3": "Idefics3-8B"}
LABELS = {"full": "No compression", "snapkv": "SnapKV (decode memory)", "visual": "Visual tokens 50% (prefill)",
          "both": "Both"}


def fig(theme, t, res, workload, out):
    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.0), dpi=160, facecolor=t["surface"], squeeze=False)
    for ax, (m, r) in zip(axes[0], res.items()):
        style(ax, t)
        cfgs = r["workloads"][workload]
        for (c, v), col in zip(cfgs.items(), t["series"]):
            x = [p["rate"] for p in v["curve"]]
            y = [p["ttft_p90"] for p in v["curve"]]
            kv = r["meta"]["configs"][c][1]
            lab = LABELS[c] + (f" {kv:.0%}" if c in ("snapkv", "both") else "")
            ax.plot(x, y, color=col, lw=2, marker="o", ms=4.5, mec=t["surface"], mew=1.0, label=lab, zorder=3)
        ax.axhline(r["slo"]["ttft_s"], color=t["ink2"], lw=1, ls="--", zorder=2)
        ax.annotate("TTFT target", (ax.get_xlim()[0], r["slo"]["ttft_s"]), textcoords="offset points",
                    xytext=(4, 4), fontsize=7.5, color=t["ink2"])
        ax.set_yscale("log")
        ax.set_xlabel("Offered load (requests per second)", color=t["ink2"], fontsize=9.5)
        ax.set_title(f"{NAMES.get(m, m)}, {r['meta']['pool_mb']} MB KV pool", color=t["ink"], fontsize=10.5, loc="left")
    axes[0][0].set_ylabel("p90 time to first token (s, log scale)", color=t["ink2"], fontsize=10)
    for txt in axes[0][0].legend(frameon=False, fontsize=8, loc="upper left").get_texts():
        txt.set_color(t["ink2"])
    fig.tight_layout()
    fig.savefig(out / f"serving_online_{theme}.png", facecolor=t["surface"], bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workload", default="long")
    a = ap.parse_args()
    res = json.load(open(a.res))
    res = {m: res[m] for m in sorted(res, key=lambda m: list(NAMES).index(m) if m in NAMES else len(NAMES))}
    for theme, t in THEMES.items():
        fig(theme, t, res, a.workload, Path(a.out))


if __name__ == "__main__":
    main()
