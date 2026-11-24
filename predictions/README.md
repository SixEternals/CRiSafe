# Per-site test predictions

These are the per-site scores behind the two rows of the main results table. All 954,326 test candidates are present — nothing is sampled or filtered.

| File | Model | Rows | SHA-256 |
|---|---|---:|---|
| `crisafe_test_predictions.csv.gz` | CRISafe, deployed | 954,326 | `52d8b596b1aa513da4523c36adf2786153ab9479e17f71476da92c21b6428038` |
| `pm_cnn_test_predictions.csv.gz` | parameter-matched plain CNN | 954,326 | `845e2101970597c3242a00d1eb876e07a1e32755a78c8fff24016c9650b3eb6a` |

Both tables describe the same test cohort: 3,057 observed positives across 72 guides, and `sample_index` is the join key between them.

## Columns

Both files carry the same eleven columns, the schema of the training-export evaluation tables:

| Column | Meaning |
|---|---|
| `sample_index` | row index in the CCLMoff CSV / NPZ (join key across the two tables) |
| `sgRNA_type` | guide identifier (the `N`-bearing guide string); the grouping unit of the split |
| `on_seq` | guide sequence as stored in CCLMoff |
| `off_seq` | candidate site as stored in CCLMoff (23 or 24 nt) |
| `PAM_original`, `PAM_shuffled`, `PAM` | trinucleotide columns carried by the training export; `PAM_original`/`PAM` record the released fixed window `off_seq[20:23]` (positions 21–23, Supplementary Note S11) |
| `label` | 1 = observed off-target, 0 = never observed in the assay |
| `probability` | model score |
| `Direction`, `split` | metadata from the export (`split` is `test` for every row) |

## Reproduce the reported numbers

```bash
python scripts/verify_reported_numbers.py
```

Recomputes AUROC, AUPRC and macro Recall@10/100/500 from these two files and compares them with the values printed in the manuscript. No model or GPU involved.

## Label semantics

`label = 0` means "not observed as an off-target in the aggregated assay", not "verified safe". The negative class is therefore a mixture of true negatives and unmeasured candidates. This is the semantics the paper reports and the reason the paper reports AUPRC alongside AUROC.
