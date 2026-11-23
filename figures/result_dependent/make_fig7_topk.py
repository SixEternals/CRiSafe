#!/usr/bin/env python3
"""Fig. 7: top-k recall, macro (per guide) vs micro (pooled over positives).

Every plotted series is read from results/topk/TOPK_MACRO_MICRO_COMPARISON.csv,
the recalculated comparison table that also underlies the top-k supplement
table; nothing is typed into this script.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = Path(os.environ.get("CRISAFE_TOPK", "results/topk"))
OUT = Path(os.environ.get("CRISAFE_FIG_OUT", "figures/output"))
OUT.mkdir(parents=True, exist_ok=True)
DPI = 600
CANVAS_PX = (4157, 1819)  # fixed submission canvas, two panels
# Value of the `model` column in the comparison table under results/topk/, which
# is shipped with this repository.
CRISAFE_MODEL = "bl5_v4_pam"
ks = [1, 5, 10, 20, 50, 100, 200, 500]
plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 9, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

rnd = pd.read_csv(T / "TOPK_MACRO_MICRO_COMPARISON.csv")

def series(model, column):
    rows = rnd[rnd.model == model].sort_values("k")
    assert list(rows.k) == ks, f"{model}: expected k {ks}, got {list(rows.k)}"
    assert int(rows.n_guides_with_positives.unique()[0]) == 72
    return rows[column].to_numpy(float)

crisafe_mac = series(CRISAFE_MODEL, "macro_recall")
crisafe_mic = series(CRISAFE_MODEL, "micro_recall")
net_mac = series("crispr_net_v2", "macro_recall")
net_mic = series("crispr_net_v2", "micro_recall")
rand_mac = series(CRISAFE_MODEL, "random_macro_expectation")
rand_mic = series(CRISAFE_MODEL, "random_micro_expectation")

pd.DataFrame({"k": ks, "crisafe_macro": crisafe_mac, "crisafe_micro": crisafe_mic,
              "net_macro": net_mac, "net_micro": net_mic,
              "random_macro": rand_mac, "random_micro": rand_mic}).to_csv(
    OUT / "fig7_topk_values.csv", index=False)
print("crisafe macro@10/100/500", crisafe_mac[2], crisafe_mac[5], crisafe_mac[7])

fig, axes = plt.subplots(1, 2, figsize=(CANVAS_PX[0] / DPI, CANVAS_PX[1] / DPI), sharey=True)
ax = axes[0]
ax.plot(ks, crisafe_mac, color="#B23A48", lw=2.0, marker="o", ms=3.5, label="CRISafe (macro)")
ax.plot(ks, net_mac, color="#E3A857", lw=1.6, marker="s", ms=3.2, label="CRISPR-Net v2 (macro)")
ax.plot(ks, rand_mac, color="0.45", ls=":", lw=1.2, label="Random ranking (analytic)")
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
ax.set_xlabel("Top-k candidates per guide"); ax.set_ylabel("Recall@k"); ax.set_ylim(0, 1.02)
ax.set_title("(a) Macro: mean per-guide recall", fontsize=9, loc="left")
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=6.8, loc="upper left")

ax = axes[1]
ax.plot(ks, crisafe_mic, color="#B23A48", lw=2.0, marker="o", ms=3.5, label="CRISafe (micro)")
ax.plot(ks, net_mic, color="#E3A857", lw=1.6, marker="s", ms=3.2, label="CRISPR-Net v2 (micro)")
ax.plot(ks, rand_mic, color="0.45", ls=":", lw=1.2, label="Random ranking (analytic)")
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
ax.set_xlabel("Top-k candidates per guide"); ax.set_ylim(0, 1.02)
ax.set_title("(b) Micro: pooled over all positives", fontsize=9, loc="left")
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=6.8, loc="upper left")
for a in axes:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(w_pad=1.4)
for ext in ("pdf", "png", "svg"):
    fig.savefig(OUT/f"fig7_topk.{ext}", dpi=DPI)
print("saved")
