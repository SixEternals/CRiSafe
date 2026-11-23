#!/usr/bin/env python3
"""Fig. 5: precision-recall curves for the ablation run set.

One panel, four curves: full model, w/o PAM view, RNA-FM view only and the
PAM shuffled control. Every curve is drawn from that run's per-site test
predictions; the legend carries the average precision recomputed here.
"""
import csv
import gzip
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("CRISAFE_ROOT", "."))
RESULTS = ROOT / "results"
ARCHIVE = RESULTS / "_archive"
CANON = Path(os.environ.get("CRISAFE_CANON", "results/canonical_predictions"))
OUT = Path(os.environ.get("CRISAFE_FIG_OUT", "figures/output"))
OUT.mkdir(parents=True, exist_ok=True)
DPI = 600
CANVAS_PX = (4157, 1758)  # fixed submission canvas, so the panel fills it
plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 9,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none"})

def load(path):
    op = str(path)
    f = gzip.open(op, "rt") if op.endswith(".gz") else open(op, newline="")
    lab, pr = [], []
    with f:
        for r in csv.DictReader(f):
            score = r["probability"] if "probability" in r else r["score"]
            lab.append(int(float(r["label"]))); pr.append(float(score))
    return np.asarray(lab), np.asarray(pr)

def curve(lab, pr):
    o = np.argsort(-pr, kind="stable"); y = lab[o]
    tp = np.cumsum(y); prec = tp/np.arange(1, len(y)+1); rec = tp/y.sum()
    order = np.argsort(rec)
    return rec[order], prec[order], float(prec[y == 1].mean())

spec = {
 "full": ARCHIVE/"bl5_v4_pam/test_predictions.csv",
 "nopam": CANON/"CANONICAL_TEST_PREDICTIONS_BL5-v4-NoPAM-control.csv.gz",
 "rnafm": RESULTS/"bl0b_on_bl5split/test_predictions.csv",
 "shuf": ARCHIVE/"pam_shuffle_control/test_predictions.csv",
}
C = {}
for k, p in spec.items():
    lab, pr = load(p); C[k] = curve(lab, pr); print(k, round(C[k][2], 6))

fig, ax = plt.subplots(figsize=(CANVAS_PX[0] / DPI, CANVAS_PX[1] / DPI))
fig.subplots_adjust(left=0.072, right=0.988, top=0.962, bottom=0.152)
ax.plot(C["full"][0], C["full"][1], color="#B23A48", lw=2.0, label=f"CRISafe, full ({C['full'][2]:.3f})")
ax.plot(C["nopam"][0], C["nopam"][1], color="#E08A1E", lw=1.5, label=f"w/o PAM view ({C['nopam'][2]:.3f})")
ax.plot(C["rnafm"][0], C["rnafm"][1], color="#4C7BAB", lw=1.5, label=f"RNA-FM view only ({C['rnafm'][2]:.3f})")
ax.plot(C["shuf"][0], C["shuf"][1], color="#B5443C", lw=1.3, ls="--", label=f"PAM shuffled control ({C['shuf'][2]:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(False)
for ext in ("pdf", "png", "svg"):
    fig.savefig(OUT/f"fig5_pr_curves.{ext}", dpi=DPI)
print("saved")
