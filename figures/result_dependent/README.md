# Result-dependent figure scripts

These scripts reproduce the panels that depend on run outputs rather than on values written into the script. Fig. 8 is the exception: `make_fig8_pam_holdout.py` records its six values inline, so it runs on a fresh clone.

| Script | Figure | Inputs |
|---|---|---|
| `make_fig4_leaderboard.py` | Fig. 4, unified 14-model leaderboard | `results/external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv`, plus the CRISPR-IP and Nucleotide-Transformer export summaries and the deployed run's `results/_archive/bl5_v4_pam/summary.json` — all shipped under `results/` |
| `make_fig5_pr_curves.py` | Fig. 5, precision–recall curves | per-site prediction tables for the four plotted runs (full / no-PAM / RNA-FM-only / PAM-shuffled). Only the deployed run ships one (`predictions/`); the other three require retraining |
| `make_fig7_topk.py` | Fig. 7, top-k recall, macro vs micro | `results/topk/TOPK_MACRO_MICRO_COMPARISON.csv` (shipped) |
| `make_fig8_pam_holdout.py` | Fig. 8, AUPRC on held-out PAM motifs | none (values inline; cross-PAM holdout table) |

## Input paths

Each script collects its inputs in one block of path constants at the top of the file. The shipped inputs live under `results/`; the archive directory names below `results/_archive/` are our own working labels, not a scheme you have to reproduce — retargeting a script means editing a handful of lines and nothing in the plotting code. The model identifiers the scripts look up (the `model` column of the comparison and top-k tables) are kept consistent with the shipped tables; Fig. 4 maps them to display names through `LABELS`, and Fig. 7 labels bars from display names as well, so the panel content never depends on the internal identifiers.
