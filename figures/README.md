# Figure code

Plotting code for the main figures. Each script is standalone (Matplotlib only) and writes PDF + PNG into `figures/output/`, which is git-ignored.

## Runs as-is

These scripts carry the plotted values inline, copied from the result tables, so they run on a fresh clone:

| Manuscript figure | Script | Notes |
|---|---|---|
| Fig. 1 — problem setup and three views | `make_fig1_three_views.py` | schematic |
| Fig. 2 — run-state encoding example | `make_fig2_run_states.py` | schematic |
| Fig. 3 — evaluation workflow | `make_fig3_workflow.py` | schematic |
| Fig. 6 — component ablation and fusion strategy | `make_fig6_ablation_fusion.py` | ablation and fusion AUPRC values inline |

```bash
python figures/make_fig1_three_views.py
```

## Requires run outputs

`result_dependent/` holds the scripts for Fig. 4, 5, 7 and 8. The Fig. 4, 7 and 8 scripts read shipped inputs (the comparison and top-k tables, the export summaries and the deployed run summary) or carry their values inline, so they run on a fresh clone; the Fig. 5 script additionally needs the per-site prediction tables of three ablation runs, of which only the full model's is shipped. See `result_dependent/README.md` for the exact input each one expects.

| Manuscript figure | Script | Input |
|---|---|---|
| Fig. 4 — unified leaderboard | `result_dependent/make_fig4_leaderboard.py` | comparison CSV + export summaries + `results/crisafe/summary.json` (all shipped) |
| Fig. 5 — precision–recall curves | `result_dependent/make_fig5_pr_curves.py` | per-site predictions of the ablation variants |
| Fig. 7 — top-k recall | `result_dependent/make_fig7_topk.py` | `results/topk/TOPK_MACRO_MICRO_COMPARISON.csv` |
| Fig. 8 — AUPRC on PAM-holdout motifs | `result_dependent/make_fig8_pam_holdout.py` | six holdout values inline (cross-PAM holdout table) |

For a quick check of the numbers these figures display, use `scripts/verify_reported_numbers.py`, which needs no run directory.
