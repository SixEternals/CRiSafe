# Per-site test predictions

These are the per-site scores behind the CRISafe and Plain-CNN reference rows of manuscript Tables 3 and 5. All 954,326 test candidates are present — nothing is sampled or filtered.

| File | Model | Rows | SHA-256 |
|---|---|---:|---|
| `crisafe_test_predictions.csv.gz` | CRISafe, reference | 954,326 | `52d8b596b1aa513da4523c36adf2786153ab9479e17f71476da92c21b6428038` |
| `pm_cnn_test_predictions.csv.gz` | parameter-matched plain CNN | 954,326 | `845e2101970597c3242a00d1eb876e07a1e32755a78c8fff24016c9650b3eb6a` |

Both tables describe the same test cohort: 3,057 observed positives across 72 guides, and `sample_index` is the join key between them.

## Columns

Both files carry the same eleven columns, the schema of the training-export evaluation tables:

| Column | Meaning |
|---|---|
| `sample_index` | row index in the CCLMoff CSV / NPZ (join key across the two tables) |
| `sgRNA_type` | guide identifier (the `N`-bearing guide string); the grouping unit of the split |
| `on_seq` | guide sequence as stored in CCLMoff |
| `off_seq` | Candidate sequence as stored in CCLMoff. Each file contains 5 records of 22 nt, 735,927 of 23 nt and 218,394 of 24 nt. |
| `PAM_original`, `PAM_shuffled`, `PAM` | Export annotations. See [DATA.md](../DATA.md) for the distinction between exported metadata and historical inputs. |
| `label` | 1 = observed positive, 0 = unobserved candidate in the source dataset |
| `probability` | model score |
| `Direction`, `split` | metadata from the export (`split` is `test` for every row) |

## Scope and provenance

Each file contains 954,326 test records. The model-specific scores refer to one reference run each. The archived checks cover AUROC, pooled AP and the historical recall budgets. They do not cover all of Table 3, Table 6 or S11–S15.

The tables contain source sequences and row identifiers. They are extracts of [weian Du, CCLMoff v2](https://doi.org/10.6084/m9.figshare.27080566.v2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with annotations and scores added here. See [data provenance](../DATA.md) for modifications and the difference between exported fields and historical inputs.

Label 1 denotes an observed positive in the source dataset. Label 0 denotes an unobserved candidate. It does not establish a confirmed negative or the absence of off-target activity.
