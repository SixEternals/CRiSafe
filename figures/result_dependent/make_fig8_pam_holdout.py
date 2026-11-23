#!/usr/bin/env python3
"""Fig. 8 -- AUPRC on three strict PAM-holdout motifs, CRISafe vs the PAM-ablated variant.

The six bars are the strict cross-PAM holdout runs; the same numbers are
tabulated in the manuscript's cross-PAM holdout table.  Every bar is drawn solid: run provenance is not encoded
in the figure.

Output: --out-prefix.{png,pdf,svg} at 600 DPI, 7.0 x 4.1 in (4200 x 2460 px).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "Nimbus Sans",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
})

ARMS = ("CRISafe", "PAM-ablated")
COLORS = {"CRISafe": "#1F4E79", "PAM-ablated": "#B4573C"}
LABELS = {"CRISafe": "CRISafe (PAM encoder)", "PAM-ablated": "PAM-ablated (NoPAM)"}

# motif -> (AUPRC with PAM, AUPRC with the PAM encoder ablated, candidate sites, positives)
HOLDOUT = {
    "AGG": (0.0276, 0.2038, "277,247", "744"),
    "TGG": (0.1040, 0.0510, "292,861", "703"),
    "CGG": (0.4329, 0.2705, "46,592", "186"),
}
MOTIFS = list(HOLDOUT)


def build():
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.97, bottom=0.16)

    width = 0.34
    offsets = {"CRISafe": -width / 2 - 0.01, "PAM-ablated": width / 2 + 0.01}
    xpos = {m: i for i, m in enumerate(MOTIFS)}

    for motif in MOTIFS:
        crisafe, ablated, sites, positives = HOLDOUT[motif]
        for arm, value in zip(ARMS, (crisafe, ablated)):
            x = xpos[motif] + offsets[arm]
            color = COLORS[arm]
            ax.bar(x, value, width=width, color=color, edgecolor=color,
                   linewidth=0.9, zorder=3)
            ax.text(x, value + 0.008, "{:.4f}".format(value), ha="center",
                    va="bottom", fontsize=7.5, color="0.15", zorder=4)
        ax.text(xpos[motif], -0.09, "{} sites / {} positives".format(sites, positives),
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6.5, color="0.35", clip_on=False)

    ax.set_xticks([xpos[m] for m in MOTIFS])
    ax.set_xticklabels(MOTIFS)
    ax.set_xlabel("Held-out PAM motif", labelpad=16)
    ax.set_ylabel("AUPRC")
    ax.set_xlim(-0.6, len(MOTIFS) - 0.4)
    ax.set_ylim(0.0, 0.50)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="0.85", lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    handles = [Patch(facecolor=COLORS[arm], edgecolor=COLORS[arm], label=LABELS[arm])
               for arm in ARMS]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              handlelength=1.6, borderaxespad=0.2)
    return fig, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-prefix",
        default=str(Path(__file__).resolve().parent / "output" / "fig8_holdout"),
    )
    args = ap.parse_args()
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig, _ = build()
    for ext in ("png", "pdf", "svg"):
        fig.savefig("{}.{}".format(args.out_prefix, ext), dpi=600)
        print("saved:", "{}.{}".format(args.out_prefix, ext))
    for motif in MOTIFS:
        c, a, s, p = HOLDOUT[motif]
        print("{:>3} CRISafe={:.4f} PAM-ablated={:.4f} cohort={} sites/{} pos".format(
            motif, c, a, s, p))


if __name__ == "__main__":
    main()
