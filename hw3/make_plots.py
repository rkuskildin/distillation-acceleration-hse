#!/usr/bin/env python3
"""Plots of HW3 from results/summary.json (written by summarize.py).

plots/latency.png  - TPOT p50 and warm TTFT p50 vs concurrency for the strategy steps
plots/mtp.png      - draft length sweep: TPOT p50 at c=1 and c=4, acceptance length
plots/tradeoff.png - quality loss (PPL ratio vs BF16) against capacity (64k sessions)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

H = Path(__file__).parent
S = json.loads((H / "results" / "summary.json").read_text())
OUT = H / "plots"
OUT.mkdir(exist_ok=True)

STEPS = [("fp8", "FP8"), ("fp8_mtp3", "FP8 + MTP3 (прод)"), ("fp8_mtp3_kv8", "FP8 + MTP3 + KV FP8"),
         ("nvfp4_mtp3", "NVFP4 + MTP3"), ("nvfp4_mtp3_kv8", "NVFP4 + MTP3 + KV FP8")]
STEPS = [(k, n) for k, n in STEPS if S.get(k, {}).get("bench")]
LEVELS = ["1", "2", "4", "8"]

# ---- latency vs concurrency ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, n in STEPS:
    b = S[k]["bench"]
    ax[0].plot([int(c) for c in LEVELS], [b[c]["p50_tpot_ms"] for c in LEVELS], "o-", label=n)
    ax[1].plot([int(c) for c in LEVELS], [b[c]["p50_ttft_ms"] / 1000 for c in LEVELS], "o-", label=n)
ax[0].axhline(20, ls="--", c="gray"); ax[0].text(5.2, 18, "цель c=1: 20 мс", color="gray", fontsize=8)
ax[0].axhline(30, ls=":", c="gray"); ax[0].text(5.2, 26.5, "цель c=4: 30 мс", color="gray", fontsize=8)
ax[1].axhline(2, ls="--", c="gray"); ax[1].text(5.2, 1.6, "цель c=1: 2 с", color="gray", fontsize=8)
ax[0].set(xscale="log", xticks=[1, 2, 4, 8], xticklabels=LEVELS, xlabel="одновременных запросов",
          ylabel="TPOT p50, мс", title="Время на токен ответа")
ax[1].set(xscale="log", xticks=[1, 2, 4, 8], xticklabels=LEVELS, xlabel="одновременных запросов",
          ylabel="TTFT p50, с", title="Время до первого токена (промпт 28k)")
for a in ax:
    a.minorticks_off()
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "latency.png", dpi=130)

# ---- MTP draft length ----
mtp = [(0, "fp8")] + [(k, f"fp8_mtp{k}") for k in (1, 2, 3, 5)]
mtp = [(k, c) for k, c in mtp if S.get(c, {}).get("bench")]
fig, ax = plt.subplots(figsize=(6, 4))
ks = [k for k, _ in mtp]
for lvl, st in (("1", "o-"), ("4", "s-")):
    ax.plot(ks, [S[c]["bench"][lvl]["p50_tpot_ms"] for _, c in mtp], st, label=f"TPOT p50, c={lvl}")
ax.set(xlabel="длина черновика MTP (0 = без MTP)", ylabel="мс", title="Подбор длины черновика MTP (FP8)")
ax2 = ax.twinx()
ax2.plot(ks[1:], [S[c]["bench"]["1"]["accept_len"] for _, c in mtp[1:]], "^--", c="gray", label="принято за шаг")
ax2.set_ylabel("средняя длина принятия, токенов")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "mtp.png", dpi=130)

# ---- quality vs capacity ----
fig, ax = plt.subplots(figsize=(6, 4))
# FP8 with and without MTP have the same weights, hence the same PPL: label them with offsets
OFF = {"fp8": (-10, 8), "fp8_mtp3": (5, -14), "fp8_mtp3_kv8": (5, 6), "nvfp4_mtp3": (-75, 6),
       "nvfp4_mtp3_kv8": (-110, -14)}
for k, n in STEPS:
    q, m = S[k].get("token_quality"), S[k]["memory"]
    if q and m.get("max_conc"):
        ax.scatter(m["max_conc"], q["all"]["ppl_ratio"], s=60)
        ax.annotate(n, (m["max_conc"], q["all"]["ppl_ratio"]), textcoords="offset points",
                    xytext=OFF.get(k, (5, 5)), fontsize=8)
ax.axhline(1.02, ls="--", c="gray"); ax.text(2.3, 1.0205, "порог PPL ×1.02", color="gray", fontsize=8)
ax.axvline(4, ls=":", c="gray"); ax.text(4.05, 1.008, "цель: 4 сессии", color="gray", rotation=90, fontsize=8)
ax.set_ylim(0.998, 1.024)
ax.set(xlabel="сколько запросов по 64k помещается в KV-кэш", ylabel="PPL / PPL BF16",
       title="Качество против вместимости")
fig.tight_layout(); fig.savefig(OUT / "tradeoff.png", dpi=130)
print("plots:", *sorted(p.name for p in OUT.glob("*.png")))
