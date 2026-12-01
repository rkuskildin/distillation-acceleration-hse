#!/usr/bin/env python3
"""Plots for the HW2 report from results/eval.jsonl and results/search_path.json.

    python plot_results.py            # writes results/tradeoff.png, results/layer_importance.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
rows = [json.loads(l) for l in (R / "eval.jsonl").read_text().splitlines()]

# ---- 1. quality vs decode speed -------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
groups = {
    "base": ([r for r in rows if r["name"].endswith("_base")], "o", "#1f6feb"),
    "greedy pruning (Q4_K_M)": ([r for r in rows if "prune" in r["name"]], "s-", "#d1242f"),
    "naive: deep block (Q4_K_M)": ([r for r in rows if "naive" in r["name"]], "^", "#8250df"),
}
for ax, key, label, log in ((axes[0], "ppl", "WikiText-2 test PPL (log)", True),
                            (axes[1], "hellaswag", "HellaSwag acc_norm, % (400 tasks)", False)):
    for gname, (g, style, color) in groups.items():
        ax.plot([r["decode_tok_s"] for r in g], [r[key] for r in g], style, color=color, label=gname)
        for r in g:
            ax.annotate(r["name"].replace("q4_", ""), (r["decode_tok_s"], r[key]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("decode, tokens/s (RTX 3060, tg128)")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=8, loc="lower left")
fig.suptitle("Qwen3.8-27B: quality vs decode speed")
fig.tight_layout()
fig.savefig(R / "tradeoff.png", dpi=130)

# ---- 2. leave-one-out importance (round 1 of the search) ------------------
path = json.loads((R / "search_path.json").read_text())
base = path[0]["ppl"]
s = {int(k): v for k, v in path[1]["round_scores"].items()}
xs = sorted(s)
fig, ax = plt.subplots(figsize=(11, 3.4))
colors = ["#d1242f" if (i + 1) % 4 == 0 else "#1f6feb" for i in xs]  # full attention every 4th layer
ax.bar(xs, [s[i] - base for i in xs], color=colors)
ax.set_yscale("symlog", linthresh=0.5)
ax.set_xlabel("layer removed (blue: Gated-DeltaNet, red: full attention)")
ax.set_ylabel("Δ calibration PPL (symlog)")
ax.set_title(f"Leave-one-out layer importance on IQ3_XXS, base calibration PPL = {base:.2f}")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(R / "layer_importance.png", dpi=130)
print("ok")
