# CRISafe

**CRISafe shows how pooling across guides can reverse rankings of CRISPR–Cas9 off-target predictors**

CRISafe combines RNA-FM, explicit guide–target pairing and PAM context. The manuscript asks whether predictor rankings change when the same candidates are ranked together or separately within each guide. The two single-branch configurations reverse order under these two scopes.

The study compares **15 configurations** on one test partition. Plain-CNN leads in pooled average precision for the reference runs. Across three runs per model, full CRISafe leads the three repeatedly trained models in mean pooled AP and macro recall at all three reported budgets. These comparisons use different sets of runs.

**Software coverage.** This repository includes two reference prediction files and earlier benchmark material. The manuscript's Figure 4 covers ranking scope and Figure 5 compares 15 configurations. See the [table and figure map](MANUSCRIPT.md) for Tables 3, 5 and 6 and the separate, unpublished workbooks S11–S15.

## Model overview

CRISafe scores a candidate off-target site through three views:

1. **Sequence view** — a fully fine-tuned RNA-FM encoder over `guide` and candidate DNA.
2. **Mismatch-structure (run) view** — 16 guide–target base-pair tokens for protospacer positions 1–20, a 128-dimensional position embedding, and two kernel-3 convolutions (effective receptive field 5).
3. **PAM view** — the fixed window at positions 21–23 of the candidate site (`off_seq[20:23]`), as a 12-dimensional one-hot (3 positions × 4 bases).

The three embeddings are concatenated and passed to a small MLP trained with focal loss.

The distributed scores cover the parameter-matched Plain-CNN control and full CRISafe. See manuscript Table 5 for the comparison and DATA.md for the distinction between exported fields and model inputs.

## Reference results for the two distributed prediction files

Fixed split `splits/formal_split_bl5_seed42.json`: 954,326 test sites, 3,057 positives, 72 guides.

| Model | AUROC | AUPRC |
|---|---:|---:|
| CRISafe (reference) | 0.9842 | 0.5313 |
| Parameter-matched CNN | 0.9837 | 0.5413 |

Historical top-k recall of full CRISafe, macro over the 72 test guides: **0.412 / 0.781 / 0.954** at k = 10 / 100 / 500.

## Checks for the two archived runs

The two per-site prediction tables in `predictions/` are the ones behind the table above. No checkpoint, no data download, no training:

```bash
pip install -r requirements.txt
python scripts/verify_reported_numbers.py
```

Expected output (tolerance 5e-4):

```
== crisafe: 954,326 sites, 3,057 positives, 72 guides
  auroc      recomputed 0.984194   reported 0.984200   delta -0.000006   ok
  auprc      recomputed 0.531281   reported 0.531300   delta -0.000019   ok
  macro@10   recomputed 0.412124   reported 0.412000   delta +0.000124   ok
  macro@100  recomputed 0.781005   reported 0.781000   delta +0.000005   ok
  macro@500  recomputed 0.953659   reported 0.954000   delta -0.000341   ok

== control: 954,326 sites, 3,057 positives, 72 guides
  auroc      recomputed 0.983686   reported 0.983700   delta -0.000014   ok
  auprc      recomputed 0.541327   reported 0.541300   delta +0.000027   ok
  macro@10   0.408612
  macro@100  0.746330
  macro@500  0.924079
```

This check uses the two archived prediction files. Its historical budgets are 10, 100 and 500. It does not verify the nine-run means, the 200-candidate budget or the ranking-scope analysis.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CUDA is required to train; CPU inference works but is slow.

## Data

Two external resources are needed for training:

- `09212024_CCLMoff_dataset.csv` → `data/cclmoff/09212024_CCLMoff_dataset.csv`
- `RNA-FM_pretrained.pth` → `data/rnafm/checkpoints/RNA-FM_pretrained.pth`

See `DATA.md` for checksums, column usage and sequence-length statistics. Then:

```bash
python scripts/convert_cclmoff_to_npz.py
python scripts/make_split.py --check    # rebuilds the grouped split and compares it to splits/
```

`make_split.py --check` prints `OK: rebuilt split is identical to splits/formal_split_bl5_seed42.json` when the split rebuilds exactly.

## Train

```bash
python scripts/train_bl5.py --config configs/bl5_v4_pam.yaml --output-dir runs/crisafe
```

Checkpoint selection uses validation AUPRC only; the test split is touched once, at the end. Test metrics go to `runs/crisafe/summary.json`.

## Evaluate and export predictions

```bash
python scripts/train_bl5.py --config configs/bl5_v4_pam.yaml \
    --output-dir runs/crisafe --eval-only --checkpoint runs/crisafe/checkpoints/best.pt
```

## Parameter-matched control

```bash
python control/pm_cnn_train.py --config configs/pm_cnn.yaml \
    --output-dir runs/pm_cnn --no-experiment-log
```

The launcher swaps the run encoder in memory; no project file is modified. The encoder itself is `control/plain_cnn_encoder.py`.

## Top-k recall

```bash
python evaluation/topk_recalculation.py --predictions runs/crisafe/test_predictions.csv \
    --ks 10,100,500
```

Outputs macro and micro recall per k, over guides (default column `sgRNA_type`).

## Baseline implementations and metric tables

The [baseline directory](baselines/README.md) includes local implementations of external architectures and internal comparisons. The [historical metric tables](results/README.md) predate the inclusion of Plain-CNN in the unified comparison. The common evaluation cohort does not imply identical training conditions.

## Repository layout


```
models/       reference model (three-view concatenation)
encoders/     run view and PAM view, plus the hand-crafted encoders of the prior baselines
utils/        sequence handling, metrics, RNA-FM loader, guardrails
scripts/      data conversion, split rebuild, training, inference, holdout construction, verification
control/      parameter-matched plain CNN
configs/      reference and control configurations
splits/       fixed grouped split (seed 42)
evaluation/   top-k and paired bootstrap utilities
figures/      historical figure scripts
predictions/  per-site test scores for the two models in the results table
baselines/    local implementations and adaptations of comparator methods
datasets/     CCLMoff dataset loading shared by every training entry point
results/      metric tables the figures read (leaderboard inputs, top-k, run summary)
```

The [plotting scripts](figures/README.md) use historical figure numbers. For current figures and supplementary workbooks refer to the manuscript and its supplementary data.

## What this repository does not ship

- Model checkpoints (399 MB each).
- The full 6.4M-row CCLMoff dataset, including its training and validation subsets.
- Embedding or token caches.
- The manuscript source.

The two test tables contain sequence fields, labels and identifiers. The split file lists guide strings for all partitions. See [data provenance](DATA.md) and [third-party notices](THIRD_PARTY.md).

## Data and licence

[DATA.md](DATA.md) describes the data and exported fields. The [MIT licence](LICENSE) covers original code. Third-party data and model resources have separate terms. See [third-party notices](THIRD_PARTY.md).

## Citation

[CITATION.cff](CITATION.cff) lists the software contributors and the six authors of the unpublished manuscript separately. Cite the upstream data separately.
