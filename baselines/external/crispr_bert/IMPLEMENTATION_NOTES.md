# CRISPR-BERT-current-formal — Implementation Notes

## Input Encoding (encoding.py)

- 26×7 matrix: 5-dim base union one-hot + 2-dim direction code
- (26,) BERT token IDs: positional tokens (1-26), not official keras_bert tokens
- (26,) segment IDs: rough split (0 for sgRNA side, 1 for off-target side)

## Model Architecture (model.py)

- MiniBERT: 2-layer transformer, d_model=256, nhead=4 (matches TinyBERT L2/H256/A4)
- CNN branch: 4 Conv1D (k=1,2,3,5 with 5/15/25/35 filters) → concat(80) → BiGRU(40)
- BERT branch: MiniBERT → BiGRU(40)
- Weighted fusion: 0.2×CNN + 0.8×BERT (matches official)
- MLP head: Dense(128)→Dropout(0.35)→Dense(64)→Dropout(0.35)→2-class logits

## Differences from Official CRISPR-BERT

| Aspect | Official | This Implementation |
|:---|:---|:---|
| Framework | Keras/TensorFlow + keras_bert | PyTorch |
| BERT weights | Pretrained TinyBERT (uncased_L-2_H-256_A-4) | Trained from scratch |
| BERT tokenizer | keras_bert tokenizer | Positional tokens (1-26) |
| GPU setup | Hardcoded CUDA_VISIBLE_DEVICES="0" | torchrun DDP |
| Split | Internal split | formal_split_bl5_seed42.json |
| Loss | categorical_crossentropy | CrossEntropyLoss |
| Checkpoint | Unknown | val AUPRC best.pt |

## Naming Convention

Recommended for PPT/main table:
- **CRISPR-BERT-style (current-formal)** or
- **CRISPR-BERT-current-formal (PyTorch reimpl.)**

Do NOT use:
- "Official CRISPR-BERT"
- "CRISPR-BERT checkpoint inference"
- "CRISPR-BERT literature score"
