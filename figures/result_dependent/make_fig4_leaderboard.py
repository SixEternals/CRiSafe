#!/usr/bin/env python3
"""make_fig4_leaderboard.py — Fig.4 unified-benchmark leaderboard (14 models).

Read-only inputs:
  results/external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv (12 models)
  results/external_baselines/crispr_ip_current_formal_v1/full/export_summary.json
  results/external_baselines/nucleotide_transformer_frozen_current_formal_v1/run1/export_summary.json
  results/_archive/bl5_v4_pam/summary.json (CRISafe row)
Output (600 DPI, PNG+PDF): figures/result_dependent/output/fig4_unified_leaderboard.{png,pdf}
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = ROOT / "results"
COMPARISON_CSV = RESULTS / "external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv"
CRISPR_IP_SUMMARY = RESULTS / "external_baselines/crispr_ip_current_formal_v1/full/export_summary.json"
NT_FROZEN_SUMMARY = RESULTS / "external_baselines/nucleotide_transformer_frozen_current_formal_v1/run1/export_summary.json"
CRISAFE_SUMMARY = RESULTS / "_archive/bl5_v4_pam/summary.json"

plt.rcParams.update({
    "font.family": "Nimbus Sans",
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

# Keys match the `model` column of the input comparison table shipped at
# results/external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv.
LABELS = {
    "BL5-v4-PAM": ("CRISafe (proposed)", "proposed"),
    "CRISPR-Net-current-formal-v2": ("CRISPR-Net (v2)", "external"),
    "Transformer-local-baseline": ("Transformer (local)", "internal"),
    "CRISPR-BERT-style current-formal": ("CRISPR-BERT (re-impl.)", "external"),
    "BL1-R9-current-formal": ("Region-prior baseline", "internal"),
    "CRISPR-DIPOFF-current-formal-v1": ("CRISPR-DipOff", "external"),
    "LSTM-local-baseline": ("LSTM (local)", "internal"),
    "RNA-FM-only / BL0b": ("RNA-FM only (fine-tuned)", "internal"),
    "CCLMoff-reimpl": ("CCLMoff re-impl.", "internal"),
    "BL2-C9-current-formal": ("Discrete-run-prior baseline", "internal"),
    "AttenToCrispr-current-formal-v2": ("AttnToCRISPR", "external"),
    "DeepCRISPR-current-formal-v1": ("DeepCRISPR", "external"),
    "crispr_ip_current_formal": ("CRISPR-IP", "external"),
    "nucleotide_transformer_frozen_current_formal": ("Nucleotide Transformer (frozen)", "external"),
}

COLORS = {"proposed": "#B23A48", "internal": "#7A93B5", "external": "#E3A857"}


def load():
    rows = {}
    with open(COMPARISON_CSV) as f:
        for r in csv.DictReader(f):
            rows[r["model"]] = (float(r["auroc"]), float(r["auprc"]))
    for path, key in [
        (CRISPR_IP_SUMMARY, "crispr_ip_current_formal"),
        (NT_FROZEN_SUMMARY, "nucleotide_transformer_frozen_current_formal"),
    ]:
        m = json.load(open(path))["test_metrics"]
        rows[key] = (m["auroc"], m["auprc"])
    assert len(rows) == 14, f"expected 14 models, got {len(rows)}"
    # The CRISafe bar is drawn from that run's own summary; the comparison CSV carries the same two values.
    crisafe = json.load(open(CRISAFE_SUMMARY))["test_metrics"]
    assert (round(crisafe["auroc"], 4), round(crisafe["auprc"], 4)) == rows["BL5-v4-PAM"], \
        "run summary and comparison CSV disagree on the CRISafe row"
    rows["BL5-v4-PAM"] = (crisafe["auroc"], crisafe["auprc"])
    return rows


def main():
    rows = load()
    items = sorted(
        [(LABELS[k][0], LABELS[k][1], v[0], v[1]) for k, v in rows.items()],
        key=lambda t: t[3],
    )
    names = [t[0] for t in items]
    cats = [t[1] for t in items]
    aurocs = [t[2] for t in items]
    auprcs = [t[3] for t in items]

    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.90, bottom=0.14)
    ypos = range(len(items))
    bars = ax.barh(ypos, auprcs, height=0.62,
                   color=[COLORS[c] for c in cats],
                   edgecolor="0.25", linewidth=0.5)
    for y, (a, p, name) in enumerate(zip(aurocs, auprcs, names)):
        ax.text(p + 0.006, y, f"{p:.4f}", va="center", fontsize=8)
        ax.text(0.995, y - 0.38, f"AUROC {a:.4f}", va="top", ha="right",
                fontsize=7, color="0.35", transform=ax.get_yaxis_transform())
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 0.64)
    ax.set_xlabel("AUPRC on the unified formal test split", fontsize=10)
    ax.set_title("Same-protocol comparison of 14 models (CCLMoff formal split, sgRNA-level grouping)",
                 fontsize=10.5, pad=10)

    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=COLORS["proposed"], ec="0.25", label="CRISafe (proposed)"),
        plt.Rectangle((0, 0), 1, 1, fc=COLORS["internal"], ec="0.25", label="Internal baselines (same-split retraining)"),
        plt.Rectangle((0, 0), 1, 1, fc=COLORS["external"], ec="0.25", label="External architectures (re-implemented)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.125),
              ncol=3, fontsize=7.8, framealpha=0.95, handlelength=1.2, columnspacing=1.2)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_unified_leaderboard.{ext}", dpi=600,
                    bbox_inches="tight", pad_inches=0.12)
    print("saved:", OUT / "fig4_unified_leaderboard.png")


if __name__ == "__main__":
    main()
