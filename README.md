# CRISafe

Repository: <https://github.com/SixEternals/CRiSafe>

Reference implementation for the manuscript *CRISafe: integrating explicit guide–target pairing with an RNA foundation model for CRISPR/Cas9 off-target prediction*.

CRISafe scores a candidate off-target site through three views:

1. **Sequence view** — a fully fine-tuned RNA-FM encoder over `guide` and candidate DNA.
2. **Mismatch-structure (run) view** — 16 guide–target base-pair tokens for protospacer positions 1–20, a 128-dimensional position embedding, and two kernel-3 convolutions (effective receptive field 5).
3. **PAM view** — the fixed window at positions 21–23 of the candidate site (`off_seq[20:23]`), as a 12-dimensional one-hot (3 positions × 4 bases).

The three embeddings are concatenated and passed to a small MLP trained with focal loss.

The repository also ships a **parameter-matched plain-CNN control** that replaces view 2 with a fixed one-hot base-pair input and a wider first convolution (103,069 vs 103,168 branch parameters, same receptive field, same split, same seed). The control's point estimate is higher on AUPRC and essentially tied on AUROC, and the paired guide-cluster interval includes zero; the manuscript reports it as evidence that a learnable base-pair encoding is not what drives the result. This repository lets you reproduce both models and check that claim yourself.

## Reported results

Fixed split `splits/formal_split_bl5_seed42.json`: 954,326 test sites, 3,057 positives, 72 guides.

| Model | AUROC | AUPRC |
|---|---:|---:|
| CRISafe (deployed) | 0.9842 | 0.5313 |
| Parameter-matched CNN | 0.9837 | 0.5413 |

Top-k recall of the deployed model, macro over the 72 test guides: **0.412 / 0.781 / 0.954** at k = 10 / 100 / 500.

## Verify the reported numbers without a GPU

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

This is the fastest way to check that the split, the labels and the evaluation code are the ones described in the paper.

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

## Baseline re-implementations and metric tables

Every comparator in Table 3 of the manuscript was re-implemented or adopted in PyTorch and retrained here on the same fixed split, under the same evaluation script and checkpoint rule as CRISafe; no official task checkpoint is used. The code lives in `baselines/` (see `baselines/README.md`), and the metric tables those runs produced — including the 14-model comparison that Fig. 4 reads — live in `results/`.

## Repository layout


```
models/       deployed model (three-view concatenation)
encoders/     run view and PAM view, plus the hand-crafted encoders of the prior baselines
utils/        sequence handling, metrics, RNA-FM loader, guardrails
scripts/      data conversion, split rebuild, training, inference, holdout construction, verification
control/      parameter-matched plain CNN
configs/      deployed and control configurations
splits/       fixed grouped split (seed 42)
evaluation/   top-k and paired bootstrap utilities
figures/      plotting code for the main figures
predictions/  per-site test scores for the two models in the results table
baselines/    re-implementations of the compared models and our same-protocol references
datasets/     CCLMoff dataset loading shared by every training entry point
results/      metric tables the figures read (leaderboard inputs, top-k, run summary)
```

Figures 1–8 are drawn by `figures/`. Figures S1 and S2 come from analysis scripts kept outside this repository; the caption text for both is in the manuscript's supplement.

## What this repository does not ship

- Model checkpoints (399 MB each).
- The full 6.4M-row CCLMoff dataset, including its training and validation subsets.
- Embedding or token caches.
- The manuscript source.

The per-site prediction tables in `predictions/` are the exception: they carry the
`on_seq` and `off_seq` strings of the 954,326 test-split candidates, for each of the
two models in the results table. So the test-set sequences do ship, while the 70%
training and 15% validation portions of the dataset do not. Those sequences are the
ones published with CCLMoff and remain subject to the terms of that release.

## Sequence lengths and view positions

Candidates in CCLMoff are stored at two lengths: 23 nt (20 nt protospacer + 3 nt PAM) and 24 nt (21 nt protospacer + 3 nt PAM). The run view consumes protospacer positions 1–20 in both cases, and the sequence view encodes the full string. The PAM view consumes the fixed window at positions 21–23 of the candidate string (`off_seq[20:23]`): this is the default in `encoders/pam_encoder.py` and the convention the released checkpoints were trained and evaluated under, so evaluation with a released checkpoint reproduces the published caliber. A `coord="terminal"` option reads the true terminal trinucleotide and is kept for a future gap-robust retraining; it is not the released convention. The supplement to the manuscript documents which view consumes which positions (Supplementary Note S10).

## Licence

MIT; see `LICENSE`.

The licence covers the code in this repository. The CCLMoff dataset and the RNA-FM weights are third-party resources and remain under their own terms; they are not redistributed here (see `DATA.md`). The only thing MIT asks of you is to keep the copyright and permission notices when you redistribute this code. We would also like a citation if you build on it; the reference is in `CITATION.cff`.

## Citation

See `CITATION.cff`. The manuscript citation will be updated upon publication.
