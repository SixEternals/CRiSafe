# -*- coding: utf-8 -*-
"""Fig. 2 - Run-state vocabulary: four example alignments + encoder view.

Panel (a): four guide-target alignments (isolated mismatch / run2 / run3+)
with per-position state labels beneath.
Panel (b): what the deployed encoder consumes - base-pair tokens + position
embedding + kernel-3 CNN; the four run states are the design vocabulary used
for analysis (Supplementary Note S10).

Layout target: template figures are wide-flat (aspect h/w <= 0.67). This
figure targets aspect ~0.60 -> ~10.7 cm tall at 17.8 cm width.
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

F_MATCH = "#EAF2FB"; E_MATCH = "#9CC3E8"
F_MISM  = "#F6C8B8"; E_MISM  = "#B5443C"
C_RUN   = "#E4F1DC"; E_RUN   = "#4E8B31"
C_TOKEN = "#FFF8E1"; E_TOKEN = "#C87A1B"
LW = 1.0


def text(ax, x, y, s, size=8, weight="normal", color="#111111",
         ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
            ha=ha, va=va, style=style, zorder=5)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.1, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                 mutation_scale=ms, color=color, lw=lw, zorder=1,
                 shrinkA=0, shrinkB=0))


def draw_alignment(ax, y0, guide, target, cw=3.7, x0=22.0, ch=2.0):
    """Draw one guide-target alignment row pair; mismatches highlighted."""
    n = len(guide)
    mism_pos = [i for i in range(n) if guide[i] != target[i]]
    for i in range(n):
        xx = x0 + i * cw
        is_m = i in mism_pos
        ax.add_patch(Rect((xx, y0 + 2.6), cw - 0.35, ch,
                          fc="#FFFFFF", ec="#888888", lw=0.6, zorder=2))
        text(ax, xx + (cw - 0.35) / 2, y0 + 2.6 + ch / 2, guide[i], 5.6)
        ax.add_patch(Rect((xx, y0), cw - 0.35, ch,
                          fc=(F_MISM if is_m else F_MATCH),
                          ec=(E_MISM if is_m else E_MATCH), lw=0.9, zorder=2))
        text(ax, xx + (cw - 0.35) / 2, y0 + ch / 2, target[i], 5.6,
             color=(E_MISM if is_m else "#333333"),
             weight=("bold" if is_m else "normal"))
    return mism_pos


def draw_state_row(ax, y0, states, mism_pos, cw=3.7, x0=22.0):
    """State labels under each position: m / iso / run2 / run3+."""
    state_colors = {
        "m": "#7FA6C9", "iso": "#C9862B", "run2": "#C95B2B", "run3+": "#B5443C",
    }
    for i, st in enumerate(states):
        xx = x0 + i * cw
        text(ax, xx + (cw - 0.35) / 2, y0, st, 5.2,
             color=state_colors[st], weight=("bold" if st != "m" else "normal"))


def draw_panel_a(ax):
    ax.set_xlim(0, 102)
    ax.set_ylim(-1.5, 34)
    text(ax, 2.5, 32.4, "a", 13, "bold", ha="left")
    text(ax, 52, 32.4, "The run-state vocabulary: arrangement, not count", 8.8, "bold")

    guide = "ACGTACCGTACGTTACGACT"  # 20 nt

    # example 1: isolated single mismatch (count 1), position 17
    t1 = list(guide); t1[16] = "T" if guide[16] != "T" else "A"
    # example 2: two isolated mismatches (count 2), positions 4 and 14
    t2 = list(guide); t2[3] = "A" if guide[3] != "A" else "G"; t2[13] = "C" if guide[13] != "C" else "A"
    # example 3: run2, positions 7-8 — same mismatch COUNT as example 2, different arrangement
    t3 = list(guide); t3[6] = "A" if guide[6] != "A" else "C"; t3[7] = "A" if guide[7] != "A" else "C"
    # example 4: run3+, positions 11-13
    t4 = list(guide)
    t4[10] = "A"  # guide[10]='G'
    t4[11] = "A"  # guide[11]='T'
    t4[12] = "C"  # guide[12]='A'

    y = 24.6
    for tlist, title in ((t1, "isolated: single mismatch (count 1)"),
                          (t2, "two isolated mismatches (count 2)"),
                          (t3, "run2: two consecutive mismatches (count 2 - same count, different arrangement)"),
                          (t4, "run3+: three or more consecutive mismatches (count 3)")):
        tstr = "".join(tlist)
        text(ax, 6.5, y + 5.1, title, 6.6, weight="bold", ha="left")
        text(ax, 2.5, y + 3.3, "guide:", 5.8, ha="left", color="#555555")
        text(ax, 2.5, y + 1.0, "target:", 5.8, ha="left", color="#555555")
        mism = draw_alignment(ax, y, guide, tstr)
        # build state labels
        states = []
        i = 0
        n = len(guide)
        mask = [g != t for g, t in zip(guide, tstr)]
        while i < n:
            if not mask[i]:
                states.append("m"); i += 1; continue
            j = i
            while j < n and mask[j]:
                j += 1
            runlen = j - i
            code = "iso" if runlen == 1 else ("run2" if runlen == 2 else "run3+")
            for _ in range(i, j):
                states.append(code)
            i = j
        draw_state_row(ax, y - 1.2, states, mism)
        y -= 7.4

    # legend line
    text(ax, 22.0, -0.55, "state labels:  m = match    iso = isolated    run2 = two consecutive    run3+ = 3+ consecutive   ·   every position inside a run carries that run's label",
         5.6, color="#555555", ha="left")


def draw_panel_b(ax):
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 23)
    text(ax, 2.5, 21.4, "b", 13, "bold", ha="left")
    text(ax, 52, 21.4, "What the deployed mismatch-structure view consumes", 8.8, "bold")

    # left: token track for positions 1..20 (schematic, 10 shown)
    x0 = 3.0; cw = 4.6; y0 = 13.2
    text(ax, x0, y0 + 4.6, "base-pair token per position (16 possible)", 6.4,
         weight="bold", ha="left")
    demo = [("A·A", "m"), ("C·C", "m"), ("G·T", "run2"), ("T·C", "run2"),
            ("A·A", "m"), ("C·C", "m"), ("G·G", "m"), ("T·A", "iso"),
            ("A·A", "m"), ("C·C", "m")]
    for i, (pair, st) in enumerate(demo):
        xx = x0 + i * cw
        is_m = st == "m"
        ax.add_patch(Rect((xx, y0), cw - 0.5, 3.0,
                          fc=(C_TOKEN if not is_m else F_MATCH),
                          ec=(E_TOKEN if not is_m else E_MATCH), lw=0.9, zorder=2))
        text(ax, xx + (cw - 0.5) / 2, y0 + 1.5, pair, 5.4,
             color=("#333333" if is_m else E_TOKEN),
             weight=("normal" if is_m else "bold"))
        text(ax, xx + (cw - 0.5) / 2, y0 - 1.3, str(i + 1), 4.6, color="#777777")
    text(ax, x0 + 10 * cw + 1.0, y0 + 1.5, "... pos 20", 5.6, color="#777777", ha="left")

    # middle: + position embedding
    xb = 55.0
    text(ax, xb, y0 + 1.5, "+", 12, weight="bold")
    text(ax, xb + 6.0, y0 + 1.5, "learned position embedding", 6.6, ha="left")

    # arrow to CNN block
    arrow(ax, 30.0, y0 - 3.2, 30.0, 8.6, color="#555555", lw=1.1)

    # CNN block
    box_y = 2.4; box_h = 6.0
    ax.add_patch(FancyBboxPatch((8.0, box_y), 56.0, box_h,
                 boxstyle="round,pad=0,rounding_size=0.9",
                 fc=C_RUN, ec=E_RUN, lw=1.1, zorder=2))
    text(ax, 36.0, box_y + box_h - 1.6,
         "kernel-3 convolution ×2 (each layer sees 3 positions; stacked receptive field = 5 positions)",
         6.8, weight="bold", color=E_RUN)
    text(ax, 36.0, box_y + 1.5,
         "same mismatch at different positions -> different features;  runs of length ≥2 learnable vs isolated",
         6.0, color="#333333")

    # right: output
    arrow(ax, 65.0, box_y + box_h / 2, 71.0, box_y + box_h / 2, color="#555555")
    ax.add_patch(FancyBboxPatch((72.0, box_y), 27.0, box_h,
                 boxstyle="round,pad=0,rounding_size=0.9",
                 fc="#FFFFFF", ec="#4E8B31", lw=1.1, zorder=2))
    text(ax, 85.5, box_y + box_h - 1.6, "view embedding", 6.8, "bold" and "normal" or "normal", color=E_RUN)
    text(ax, 85.5, box_y + 1.5, "mean-pooled over positions 1-20, 128-d", 6.0, color="#333333")

    # note
    text(ax, 52, 0.6, "The four run states are the design vocabulary; the encoder learns them from base-pair tokens - no hard-coded state labels.",
         5.8, color="#555555", style="italic")


fig = plt.figure(figsize=(10.2, 6.1), dpi=300)
axA = fig.add_axes([0.01, 0.355, 0.98, 0.635])
axB = fig.add_axes([0.01, 0.01, 0.98, 0.325])
for ax in (axA, axB):
    ax.axis("off")
draw_panel_a(axA)
draw_panel_b(axB)
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig2_run_states.png", dpi=600, facecolor="white")
fig.savefig(OUT / "fig2_run_states.pdf", facecolor="white")
print("fig2_run_states rendered (flat aspect)")
