# Figure map

File names preserve the earlier plotting workflow. The archived scripts and current manuscript figures do not correspond one to one.

| Current manuscript | Archived material |
|---|---|
| Figures 1 and 2 · model overview and pairing | Earlier schematics in make_fig1_three_views.py and make_fig2_run_states.py |
| Figure 3 · evaluation of 15 configurations | make_fig3_workflow.py still shows the earlier set without Plain-CNN |
| Figure 4 · ranking scope | Source summaries in the separate manuscript workbook S14. See [panel locations](#checking-figures-4-and-5). |
| Figure 5 · pooled AP and macro recall at 500 | Both columns appear in manuscript Table 3. See [row locations](#checking-figures-4-and-5). |
| Figure 6 · component and fusion comparisons | Earlier plot in make_fig6_ablation_fusion.py |
| Figures 7 and 8 · recall and holdouts | Historical summaries and scripts under [result-dependent plots](result_dependent/README.md) |

The manuscript figure files and supplementary figure sources are outside this repository. The [manuscript map](../MANUSCRIPT.md) describes the separate workbooks.

## Checking Figures 4 and 5

These locations refer to the current author-held manuscript and its separate supplementary files. They are available to reviewers who receive those files. The software snapshot does not include the manuscript or workbooks, and there is no public link to them in this version.

| Panel | Where to check the displayed values |
|---|---|
| Figure 4A, single runs | In `Supplementary_Table_S14.xlsx`, sheet `Runs`, pair rows 8–10 (RNA-FM) with rows 11–13 (pairing) by run label. For each column C–G, subtract the pairing value from the RNA-FM value. The five columns correspond to the five plotted rows. |
| Figure 4A, means | Sheet `Scope`, cells E5:E9, in plot order. The first four rows weight observed positives equally. The last weights guides equally. |
| Figure 4B, means and intervals | Sheet `Guide contrasts`, rows 7, 6 and 8 in plot order. Column B gives the point estimates and columns D and E give the 95% interval endpoints. Row 8 uses the better single branch per guide retrospectively. Its interval includes zero. |
| Figure 5 | In `Main_Manuscript.pdf`, Table 3 lists all 15 reference runs. Read the Pooled AP and Macro R@500 columns in table order. Table 6 reports three-run means for a different comparison. |

These sources allow a check of plotted values at the summary level. Recomputing every result from individual predictions would require additional run-level files. The two exports in [predictions](../predictions/README.md) cover the CRISafe and Plain-CNN reference rows of Figure 5 only. Neither is one of the three configurations plotted in Figure 4. The historical plotting scripts cannot regenerate the two current figures from this repository alone.
