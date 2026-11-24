# Metric tables

Same-protocol results that the figures read. All rows are evaluated on the fixed test cohort (954,326 candidates, 3,057 observed positives); the identifier column holds the run labels the figure scripts map to display names.

| File | Contents |
|---|---|
| `external_baselines/comparison/same_formal_split_with_deepcrispr_v1.csv` | the 12-model cut that Fig. 4 reads directly (the remaining two rows come from the per-run export summaries next to it) |
| `external_baselines/*/export_summary.json` | per-run export summaries for CRISPR-IP and the frozen Nucleotide Transformer |
| `crisafe/summary.json` | the deployed CRISafe run: configuration flags and test metrics |
| `topk/TOPK_MACRO_MICRO_COMPARISON.csv` | top-k recall, macro and micro, for the two leaderboard leaders |

These are evaluation outputs, not training caches: no checkpoints, embeddings or datasets are included.
