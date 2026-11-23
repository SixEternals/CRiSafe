# -*- coding: utf-8 -*-
"""Fig. 1 - CRISafe problem setup + three-view architecture (two panels).

Layout target: the manuscript template's figures are wide-flat
(aspect h/w 0.38-0.67, max height 12.3 cm at full text width). This figure
keeps aspect ~0.58 -> 10.3 cm tall at 17.8 cm width, so it flows inside a
page instead of occupying one.
"""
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

C_INPUT  = "#F2F2F2"; E_INPUT = "#666666"
C_RNA    = "#DCE9F7"; E_RNA   = "#2E6DA4"
C_RUN    = "#E4F1DC"; E_RUN   = "#4E8B31"
C_PAM    = "#FDEBD3"; E_PAM   = "#C87A1B"
C_CONCAT = "#EDE7F6"; E_CONCAT= "#5E35B1"
C_HEAD   = "#FAE3E1"; E_HEAD  = "#B5443C"
E_MATCH  = "#9CC3E8"; F_MATCH = "#EAF2FB"
F_MISM   = "#F6C8B8"; E_MISM  = "#B5443C"
LW = 1.1


def box(ax, x, y, w, h, fc, ec, lw=LW, r=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0,rounding_size={r}",
                 fc=fc, ec=ec, lw=lw, zorder=2))


def text(ax, x, y, s, size=8, weight="normal", color="#111111",
         ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
            ha=ha, va=va, style=style, zorder=5)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.1, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                 mutation_scale=ms, color=color, lw=lw, zorder=1,
                 shrinkA=0, shrinkB=0))


def draw_panel_a(ax):
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 31)

    text(ax, 2.5, 29.3, "a", 13, "bold", ha="left")
    text(ax, 52, 29.3, "Candidate site: guide-protospacer alignment + PAM",
         8.8, "bold")

    guide = "ACGTACCGTACGTTACGACT"
    target = "ACGTTCCGTACGTTACCACT"   # mismatches at positions 5 and 17
    x0, y_guide, y_target, cw, ch = 14.0, 24.6, 21.6, 3.7, 2.6
    mism_pos = {5, 17}

    text(ax, x0 - 1.4, y_guide + ch / 2, "guide (20 nt)", 6.6, ha="right")
    text(ax, x0 - 1.4, y_target + ch / 2, "candidate DNA", 6.6, ha="right")
    for i in range(20):
        xx = x0 + i * cw
        g, t = guide[i], target[i]
        is_mism = (i + 1) in mism_pos
        ax.add_patch(Rect((xx, y_guide), cw - 0.35, ch,
                          fc="#FFFFFF", ec="#888888", lw=0.6, zorder=2))
        text(ax, xx + (cw - 0.35) / 2, y_guide + ch / 2, g, 5.8)
        ax.add_patch(Rect((xx, y_target), cw - 0.35, ch,
                          fc=(F_MISM if is_mism else F_MATCH),
                          ec=(E_MISM if is_mism else E_MATCH), lw=0.9, zorder=2))
        text(ax, xx + (cw - 0.35) / 2, y_target + ch / 2, t, 5.8,
             color=(E_MISM if is_mism else "#333333"),
             weight=("bold" if is_mism else "normal"))

    for pos, lbl in ((1, "1"), (10, "10"), (20, "20")):
        xx = x0 + (pos - 1) * cw + (cw - 0.35) / 2
        text(ax, xx, y_target - 1.3, lbl, 5.6, color="#555555")
    text(ax, x0 + 9.5 * cw, y_target - 2.7,
         "position 1 = PAM-distal   <-   positions 1-20   ->   position 20 = PAM-proximal",
         5.8, color="#555555")

    px = x0 + 20 * cw + 0.9
    for i, b in enumerate(("N", "G", "G")):
        ax.add_patch(Rect((px + i * 2.3, y_target), 1.95, ch,
                          fc="#FDEBD3", ec="#C87A1B", lw=0.9, zorder=2))
        text(ax, px + i * 2.3 + 0.98, y_target + ch / 2, b, 5.8)
    text(ax, px + 3.1, y_target + 3.4, "PAM 21-23", 6.0, weight="bold", color=E_PAM)
    text(ax, px + 3.1, y_target - 1.3, "21 22 23", 5.0, color="#C87A1B")

    yb = 1.2; H = 9.2
    box(ax, 3.0, yb, 27.0, H, C_INPUT, E_INPUT)
    text(ax, 16.5, yb + H - 1.4, "full guide-target context", 6.8, weight="bold")
    text(ax, 16.5, yb + H / 2 + 0.8, "guide<sep>candidate", 6.4, style="italic")
    text(ax, 16.5, yb + H / 2 - 1.5, "(T->U on the RNA side)", 5.6, color="#555555")
    text(ax, 16.5, yb + 1.3, "-> sequence-context view (RNA-FM)", 6.4, color=E_RNA)

    box(ax, 37.5, yb, 27.0, H, C_RUN, E_RUN)
    text(ax, 51.0, yb + H - 1.4, "positions 1-20", 6.8, weight="bold")
    text(ax, 51.0, yb + H / 2 + 0.8, "per-position guide-target pair identity", 6.0)
    text(ax, 51.0, yb + H / 2 - 1.5, "mismatch arrangement: isolated vs. runs", 6.0)
    text(ax, 51.0, yb + 1.3, "-> mismatch-structure view", 6.4, color=E_RUN)

    box(ax, 72.0, yb, 27.0, H, C_PAM, E_PAM)
    text(ax, 85.5, yb + H - 1.4, "positions 21-23 (PAM)", 6.8, weight="bold")
    text(ax, 85.5, yb + H / 2 + 0.8, "recognition condition", 6.0)
    text(ax, 85.5, yb + H / 2 - 1.5, "kept separate from protospacer", 6.0)
    text(ax, 85.5, yb + 1.3, "-> PAM-condition view", 6.4, color=E_PAM)

    arrow(ax, 16.5, 20.6, 16.5, yb + H + 0.3, color=E_RNA, lw=1.0)
    arrow(ax, 51.0, 18.2, 51.0, yb + H + 0.3, color=E_RUN, lw=1.0)
    arrow(ax, 85.5, 20.6, 85.5, yb + H + 0.3, color=E_PAM, lw=1.0)


def draw_panel_b(ax):
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 34.5)

    text(ax, 2.5, 32.6, "b", 13, "bold", ha="left")
    text(ax, 52, 32.6, "Three views -> simple concatenation -> risk score", 8.8, "bold")

    VH = 7.6; GAP = 1.2
    y_top = 23.5
    ys = [y_top, y_top - (VH + GAP), y_top - 2 * (VH + GAP)]
    XB, WB = 34.0, 30.0

    text(ax, 17.0, ys[0] + VH / 2, "guide<sep>candidate\ntokens", 6.4, color="#333333")
    text(ax, 17.0, ys[1] + VH / 2, "base-pair tokens\n+ position embedding\n(20 positions)", 6.4, color="#333333")
    text(ax, 17.0, ys[2] + VH / 2, "PAM one-hot\n(12-d)", 6.4, color="#333333")
    for i, c in enumerate((E_RNA, E_RUN, E_PAM)):
        arrow(ax, 29.5, ys[i] + VH / 2, XB - 0.4, ys[i] + VH / 2, color=c, lw=1.1)

    box(ax, XB, ys[0], WB, VH, C_RNA, E_RNA)
    text(ax, XB + WB / 2, ys[0] + VH - 1.5, "Sequence-context view", 8.0, "bold", color=E_RNA)
    text(ax, XB + WB / 2, ys[0] + VH / 2 - 0.1, "RNA-FM, fully fine-tuned", 6.8)
    text(ax, XB + WB / 2, ys[0] + 1.6, "layer-12 -> 640-d CLS", 6.2, color="#444444")

    box(ax, XB, ys[1], WB, VH, C_RUN, E_RUN)
    text(ax, XB + WB / 2, ys[1] + VH - 1.5, "Mismatch-structure view", 8.0, "bold", color=E_RUN)
    text(ax, XB + WB / 2, ys[1] + VH / 2 - 0.1, "16 base-pair tokens (4x4) + position embedding", 5.9)
    text(ax, XB + WB / 2, ys[1] + 1.6, "kernel-3 conv x2 -> 128-d per position", 6.0, color="#444444")

    box(ax, XB, ys[2], WB, VH, C_PAM, E_PAM)
    text(ax, XB + WB / 2, ys[2] + VH - 1.5, "PAM-condition view", 8.0, "bold", color=E_PAM)
    text(ax, XB + WB / 2, ys[2] + VH / 2 - 0.1, "one-hot 12-d -> encoder 16-d", 6.6)
    text(ax, XB + WB / 2, ys[2] + 1.6, "never enters the run scan", 6.0, color="#444444")

    xc = 76.0
    total_h = 2 * (VH + GAP) + VH
    box(ax, xc, ys[2], 9.0, total_h, C_CONCAT, E_CONCAT)
    text(ax, xc + 4.5, ys[2] + total_h / 2, "simple\nconcat", 8.0, "bold", color=E_CONCAT)
    for i in range(3):
        arrow(ax, XB + WB + 0.4, ys[i] + VH / 2, xc - 0.4, ys[i] + VH / 2, color="#666666")

    xh = 88.5
    box(ax, xh, ys[1] + 0.6, 13.0, 8.6, C_HEAD, E_HEAD)
    text(ax, xh + 6.5, ys[1] + 6.8, "MLP head", 7.6, "bold", color=E_HEAD)
    text(ax, xh + 6.5, ys[1] + 4.6, "256 -> 64", 6.4, color="#444444")
    text(ax, xh + 6.5, ys[1] + 2.6, "focal loss (gamma = 2)", 5.6, color="#444444")
    arrow(ax, xc + 9.0 + 0.4, ys[2] + total_h / 2, xh - 0.4, ys[1] + 4.6, color="#666666")
    text(ax, xh + 6.5, ys[1] - 1.6, "risk score", 7.2, "bold")

    text(ax, 52, 1.2, "Run states (match / isolated / run2 / run3+) are the design vocabulary; the encoder learns them from base-pair tokens.",
         6.0, color="#555555", style="italic")


fig = plt.figure(figsize=(10.2, 5.9), dpi=300)
axA = fig.add_axes([0.01, 0.515, 0.98, 0.475])
axB = fig.add_axes([0.01, 0.01, 0.98, 0.475])
for ax in (axA, axB):
    ax.axis("off")
draw_panel_a(axA)
draw_panel_b(axB)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig1_architecture.png", dpi=600, facecolor="white")
fig.savefig(OUT / "fig1_architecture.pdf", facecolor="white")
print("fig1_architecture rewritten (two panels, flat 0.58 aspect)")
