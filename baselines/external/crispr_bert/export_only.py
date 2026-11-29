#!/usr/bin/env python3
"""Standalone export for CRISPR-BERT — no DDP, uses best.pt directly."""
import json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from utils.guardrails import check_eval_procedure
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CRISPRBertModel


def ses(auc, apr): return auc * apr / 0.60 * 100.0


data_dir = "results/external_baselines/crispr_bert_current_formal_v1/precomputed"
ckpt_path = "results/external_baselines/crispr_bert_current_formal_v1/full/checkpoints/best.pt"
out_dir = Path("results/external_baselines/crispr_bert_current_formal_v1/full")

check_eval_procedure(ckpt_path, "best", require_exists=True)

dev = torch.device("cuda:0")
X = np.load(f"{data_dir}/X_test.npy", mmap_mode='r')
B = np.load(f"{data_dir}/B_test.npy", mmap_mode='r')
S = np.load(f"{data_dir}/S_test.npy", mmap_mode='r')
y = np.load(f"{data_dir}/y_test.npy")
rids = np.load(f"{data_dir}/rids_test.npy")
sgrs = np.load(f"{data_dir}/sgrs_test.npy", allow_pickle=True)

model = CRISPRBertModel().to(dev)
ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
model.load_state_dict(ck["model_state_dict"])
model.eval()

bs = 512; n = len(y)
preds = np.zeros(n, dtype=np.float32)
for start in range(0, n, bs):
    end = min(start + bs, n)
    with torch.no_grad():
        x = torch.from_numpy(X[start:end].copy()).float().to(dev)
        b = torch.from_numpy(B[start:end].copy()).long().to(dev)
        s = torch.from_numpy(S[start:end].copy()).long().to(dev)
        logits = model(x, b, s)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds[start:end] = probs.cpu().numpy()

lb = y.astype(int); pr = preds.astype(float)
n_pos = int(lb.sum())
auroc = float(roc_auc_score(lb, pr)); auprc = float(average_precision_score(lb, pr))
f1 = float(f1_score(lb, (pr >= 0.5).astype(int)))
mcc = float(matthews_corrcoef(lb, (pr >= 0.5).astype(int)))
valid = bool(n == 954326 and n_pos == 3057 and n-n_pos == 951269 and np.isfinite(pr).all())

# CSV
df = pd.DataFrame({"id": rids, "sgRNA_type": sgrs, "label": lb, "pred": pr, "split": "test"})
df.to_csv(out_dir / "test_predictions.csv", index=False)

# Export summary
export = {"n_predictions": n, "observed_positive": n_pos, "unobserved_candidate": n-n_pos,
          "positive_rate": float(n_pos/n), "auroc": auroc, "auprc": auprc, "ses": ses(auroc, auprc),
          "f1": f1, "mcc": mcc, "metrics_research_valid": valid,
          "split_mode": "sgrna_safe", "checkpoint_type_for_test": "best",
          "output_contract": "model_returns_2class_logits;_export_pred_is_softmax1"}
(out_dir / "export_summary.json").write_text(json.dumps(export, indent=2))

print(f"Exported {n} rows")
for k in ["auroc","auprc","ses","f1","mcc","metrics_research_valid"]:
    print(f"  {k}: {export[k]}")
