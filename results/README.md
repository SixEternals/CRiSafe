# Metric tables

Same-protocol results that the figures read. All rows are evaluated on the fixed test cohort (954,326 candidates, 3,057 observed positives); the identifier column holds internal run labels, mapped to display names by the figure scripts.

| File | Contents |
|---|---|
| `external_baselines/comparison/same_formal_split_comparison.csv` | all 14 models: AUROC, AUPRC and secondary metrics from the shared evaluation script |
| `external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv` | the 12-model cut that Fig. 4 reads directly (the remaining two rows come from the per-run export summaries next to it) |
| `external_baselines/*/export_summary.json` | per-run export summaries for CRISPR-IP and the frozen Nucleotide Transformer |
| `_archive/bl5_v4_pam/summary.json` | the deployed CRISafe run: configuration flags, epoch count, validation-best epoch and test metrics |
| `topk/TOPK_MACRO_MICRO_COMPARISON.csv` | top-k recall, macro and micro, for the two leaderboard leaders |

These are evaluation outputs, not training caches: no checkpoints, embeddings or datasets are included.
