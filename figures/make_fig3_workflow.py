# -*- coding: utf-8 -*-
"""Fig. 3 - Unified evaluation workflow: grouped split -> train -> select ->
frozen test cohort -> metrics (all 14 models)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle as Rect

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "dejavuserif",
})

C_DATA = "#F2F2F2"; E_DATA = "#666666"
C_SPLIT= "#DCE9F7"; E_SPLIT= "#2E6DA4"
C_TRAIN= "#E4F1DC"; E_TRAIN= "#4E8B31"
C_SEL  = "#FDEBD3"; E_SEL  = "#C87A1B"
C_TEST = "#EDE7F6"; E_TEST = "#5E35B1"
C_MET  = "#FAE3E1"; E_MET  = "#B5443C"
LW = 1.1


def box(ax, x, y, w, h, fc, ec, lw=LW, r=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0,rounding_size={r}",
                 fc=fc, ec=ec, lw=lw, zorder=2))


def text(ax, x, y, s, size=8, weight="normal", color="#111111",
         ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
            ha=ha, va=va, style=style, zorder=5)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.2, ms=8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                 mutation_scale=ms, color=color, lw=lw, zorder=1,
                 shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=300)
ax.set_xlim(0, 102)
ax.set_ylim(0, 46)
ax.axis("off")

# Title
text(ax, 51, 43.6, "One protocol for all 14 models: split, train, select, score",
     9.0, "bold")

# ---------- Row 1: data -> split ----------
box(ax, 2.0, 30.0, 20.0, 9.0, C_DATA, E_DATA)
text(ax, 12.0, 36.4, "Aggregated CCLMoff", 7.4, "bold")
text(ax, 12.0, 33.9, "6,393,373 candidate sites", 6.2)
text(ax, 12.0, 31.7, "0.61% observed positives", 6.2, color="#555555")

box(ax, 28.0, 30.0, 24.0, 9.0, C_SPLIT, E_SPLIT)
text(ax, 40.0, 36.4, "Formal grouped split", 7.4, "bold", color=E_SPLIT)
text(ax, 40.0, 34.1, "grouped by guide type", 6.2)
text(ax, 40.0, 31.9, "one group -> exactly one partition", 6.0, color="#555555")

arrow(ax, 22.0, 34.5, 27.6, 34.5)

# partition bars
py = 22.0; ph = 4.6
parts = [
    ("train",  4,697,495, "#B8D4F0", 45.0),
    ("validation", 741,552, "#DCe9F7", 14.0),
    ("test", 954,326, "#B39DDB", 20.0),
]
# draw stacked bar manually
x = 28.0
segs = [
    ("train  4.70M", 26.0, "#AFC9E8", "#2E6DA4", True),
    ("val  0.74M", 9.0, "#D3E3F4", "#2E6DA4", False),
    ("test  0.95M", 11.0, "#C7B8E8", "#5E35B1", False),
]
for name, w, fc, ec, inside in segs:
    ax.add_patch(Rect((x, py), w, ph, fc=fc, ec=ec, lw=0.9, zorder=2))
    if inside:
        text(ax, x + w / 2, py + ph / 2, name, 6.2)
    else:
        text(ax, x + w / 2, py + ph + 1.2, name, 5.8)
    x += w
text(ax, 28.0, py - 1.6, "partition sizes (sites)", 5.8, color="#555555", ha="left")
arrow(ax, 40.0, 29.6, 40.0, py + ph + 0.4)

# unseen-group callout
box(ax, 78.0, py - 1.2, 22.0, ph + 2.4, "#FFF3F2", "#B5443C")
text(ax, 89.0, py + ph / 2 + 0.8, "72 guide-type groups in test", 5.8, weight="bold", color="#B5443C")
text(ax, 89.0, py + ph / 2 - 1.4, "never seen in train / validation", 5.4, color="#B5443C")
arrow(ax, 72.4, py + ph / 2, 77.6, py + ph / 2, color="#B5443C", lw=1.0)

# ---------- Row 2: train / select ----------
box(ax, 4.0, 8.5, 26.0, 10.5, C_TRAIN, E_TRAIN)
text(ax, 17.0, 16.4, "Train each model (×14)", 7.4, "bold", color=E_TRAIN)
text(ax, 17.0, 13.9, "same split, same label semantics", 6.0)
text(ax, 17.0, 11.6, "architecture / loss per model retained", 6.0, color="#555555")

box(ax, 38.0, 8.5, 24.0, 10.5, C_SEL, E_SEL)
text(ax, 50.0, 16.4, "Checkpoint selection", 7.4, "bold", color=E_SEL)
text(ax, 50.0, 13.9, "validation AUPRC, best (not last)", 6.0)
text(ax, 50.0, 11.6, "no test information used", 6.0, color="#555555")

box(ax, 70.0, 8.5, 28.0, 10.5, C_TEST, E_TEST)
text(ax, 84.0, 16.4, "Frozen test cohort", 7.4, "bold", color=E_TEST)
text(ax, 84.0, 13.9, "954,326 sites · 3,057 observed positives", 6.0)
text(ax, 84.0, 11.6, "every model, ablation, control scored here", 6.0, color="#555555")

arrow(ax, 30.2, 13.75, 37.6, 13.75)
arrow(ax, 62.2, 13.75, 69.6, 13.75)
arrow(ax, 84.0, 21.4, 84.0, 19.4)

# ---------- Row 3: metrics ----------
box(ax, 33.0, 0.5, 36.0, 5.6, C_MET, E_MET)
text(ax, 51.0, 4.4, "Reported jointly, once per model", 7.2, "bold", color=E_MET)
text(ax, 51.0, 2.0, "AUROC · AUPRC · top-k recall", 6.6)
arrow(ax, 84.0, 8.1, 84.0, 6.0, color="#999999", lw=1.0)
arrow(ax, 83.6, 3.3, 69.4, 3.3, color="#999999", lw=1.0)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig3_workflow.png", dpi=600, facecolor="white")
fig.savefig(OUT / "fig3_workflow.pdf", facecolor="white")
print("fig3_workflow rendered")
