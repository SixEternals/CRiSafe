# Baseline re-implementations

One directory per comparator from the manuscript's unified benchmark. Every model here was **re-implemented or adopted in PyTorch and retrained by us on this repository's fixed split** (`splits/formal_split_bl5_seed42.json`), under the same evaluation script and best-checkpoint rule as CRISafe; none was run from an official task checkpoint. The published architectures are under `external/`, our own same-protocol reference models under `internal/`, and the two hand-crafted priors that precede the learnable views are trained by `../scripts/train_bl1_bl2_current_formal.py`.

Each directory holds the encoding (`encoding.py`), the model, a training entry point and, where the run needed them, precompute/export helpers and a YAML configuration. Inputs are the encoded tensors produced from the CCLMoff cohort by `datasets/cclmoff_dataset.py`; metrics go through `utils/guardrails.py`, which enforces the shared protocol (fixed split, explicit `split_mode`, test evaluation from the best checkpoint, AUROC and AUPRC reported together).

`../results/external_baselines/comparison/` carries the metric tables these runs produced, which is what Fig. 4 and Table 3 of the manuscript are drawn from.
