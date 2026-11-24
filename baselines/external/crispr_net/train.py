#!/usr/bin/env python3
"""Train CRISPR-Net-current-formal v2 on CCLMoff sgrna_safe split.

Fixes vs v1:
  - model returns raw logits (no Sigmoid); loss uses BCEWithLogits
  - evaluate/export apply torch.sigmoid before sklearn
  - early stopping with patience=5, min_delta=1e-5
  - smoke writes to v2/smoke/, full writes to v2/full/
  - clean shutdown only (no kill)

Protocol: [use_rnafm=false, split_mode=sgrna_safe,
                       focal_loss=True, checkpoint_selection=val_auprc_best]
"""
from __future__ import annotations

import argparse, json, os, sys, time, yaml
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, f1_score,
                              matthews_corrcoef, roc_auc_score)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from datasets.cclmoff_dataset import load_cclmoff_dataframe
from utils.guardrails import check_eval_procedure, check_model_config, report_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding import encode_crispr_net
from model import CRISPRNetModel


# ── split ──
def formal_group_json_split(labels, group_labels, split_cfg):
    sp = Path(split_cfg["formal_split_json"])
    if not sp.exists():
        raise FileNotFoundError(str(sp))
    p = json.loads(sp.read_text())
    gs = {n: set(str(x) for x in p["splits"][n]["sgRNA_types"]) for n in ("train","val","test")}
    for a, b in [("train","val"),("train","test"),("val","test")]:
        ov = sorted(gs[a] & gs[b])
        if ov: raise RuntimeError(f"leak: {a}-{b}: {ov}")
    idx = np.arange(len(labels), dtype=np.int64)
    return {n: idx[np.isin(group_labels.astype(str), sorted(gs[n]))] for n in ("train","val","test")}


# ── dataset ──
class CNStreamingDataset(Dataset):
    def __init__(self, df, on_col="sgRNA_seq", off_col="off_seq"):
        df = df.reset_index(drop=True)
        self.lbl = df["label"].to_numpy(np.float32)
        self.rid = df["source_row"].to_numpy(np.int64)
        self.sgr = df["sgRNA_type"].to_numpy(str)
        self.on  = df[on_col].to_numpy(str)
        self.off = df[off_col].to_numpy(str)
    def __len__(self): return len(self.lbl)
    def __getitem__(self, i):
        x = encode_crispr_net(str(self.on[i]), str(self.off[i]))
        return (torch.from_numpy(x), torch.tensor(self.lbl[i]), self.rid[i], self.sgr[i])


def ses(auc, apr): return auc * apr / 0.60 * 100.0


# ── training ──
def train_ep(model, loader, opt, crit, dev, clip):
    model.train(); tot = 0.0
    for x, y, *_ in loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = crit(model(x), y); loss.backward()
        if clip: nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step(); tot += loss.item() * x.size(0)
    return tot / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); preds, labs = [], []
    for x, y, *_ in loader:
        logits = model(x.to(dev))
        probs = torch.sigmoid(logits)  # model returns logits → convert to probability
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    return {"auroc": float(roc_auc_score(lb, pr)),
            "auprc": float(average_precision_score(lb, pr))}, pr, lb


@torch.no_grad()
def export(model, loader, dev, rids, sgrs):
    model.eval(); preds, labs, ids, sgs = [], [], [], []
    for x, y, ri, sg in loader:
        logits = model(x.to(dev))
        probs = torch.sigmoid(logits)  # model returns logits → convert to probability
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
        ids.append(ri.numpy()); sgs.append(sg)
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    ri = np.concatenate(ids); sg = np.concatenate(sgs)
    auroc = float(roc_auc_score(lb, pr)); auprc = float(average_precision_score(lb, pr))
    f1  = float(f1_score(lb, (pr >= 0.5).astype(int)))
    mcc = float(matthews_corrcoef(lb, (pr >= 0.5).astype(int)))
    n_pos = int(lb.sum()); n = len(pr)
    is_full = (n == 954326 and n_pos == 3057 and (n - n_pos) == 951269)
    valid = bool(is_full and n_pos > 0 and n_pos < n and np.isfinite(pr).all())
    df = pd.DataFrame({"id": ri, "sgRNA_type": sg, "label": lb.astype(int), "pred": pr.astype(float)})
    return df, {"n_predictions": n, "observed_positive": n_pos,
                "unobserved_candidate": n - n_pos,
                "positive_rate": float(n_pos / n), "auroc": auroc, "auprc": auprc,
                "ses": ses(auroc, auprc), "f1": f1, "mcc": mcc,
                "metrics_research_valid": valid}


# ── main ──
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    with open(args.config) as f: cfg = yaml.safe_load(f)
    check_model_config(cfg)
    if "split_mode" not in cfg: raise KeyError("split_mode missing")
    sm = cfg["split_mode"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = cfg.get("training", {}); bs = tc.get("batch_size", 256)

    smoke = args.smoke
    mr = 20000 if smoke else None
    df = load_cclmoff_dataframe(cfg["data"]["cclmoff_csv"], max_rows=mr)
    lbs = df["label"].to_numpy(np.int64)
    grp = df[cfg["data"]["group_column"]].to_numpy(str)

    sc = cfg.get("split", {})
    if "strategy" not in sc: raise KeyError("split.strategy missing")
    si = formal_group_json_split(lbs, grp, sc)

    tn = len(si["test"]); tp = int(lbs[si["test"]].sum())
    if not smoke:
        assert tn == 954326 and tp == 3057, f"test mismatch: {tn}/{tp}"
    print(f"Test: {tn}, pos={tp}")

    tr_df = df.iloc[si["train"]].copy()
    vl_df = df.iloc[si["val"]].copy()
    te_df = df.iloc[si["test"]].copy()
    if smoke:
        tr_df = tr_df.iloc[:2000]; vl_df = vl_df.iloc[:1000]; te_df = te_df.iloc[:1000]
    print(f"Train: {len(tr_df)}, Val: {len(vl_df)}, Test: {len(te_df)}")

    tr_ds = CNStreamingDataset(tr_df); vl_ds = CNStreamingDataset(vl_df); te_ds = CNStreamingDataset(te_df)
    nw = min(tc.get("num_workers", 4), 4)
    tr_ld = DataLoader(tr_ds, bs, shuffle=True, num_workers=nw, pin_memory=True)
    vl_ld = DataLoader(vl_ds, bs*2, shuffle=False, num_workers=nw, pin_memory=True)
    te_ld = DataLoader(te_ds, bs*2, shuffle=False, num_workers=nw, pin_memory=True)

    model = CRISPRNetModel(dropout=tc.get("dropout", 0.35)).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print(f"Params: {npar:,}")

    gamma = tc.get("focal_gamma", 2.0)
    class FL(nn.Module):
        def __init__(self, g=2.0): super().__init__(); self.g = g
        def forward(self, logits, targets):
            ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            return ((1 - torch.exp(-ce)) ** self.g * ce).mean()
    crit = FL(gamma)

    lr = tc.get("lr", 1e-3); wd = tc.get("weight_decay", 1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gc = tc.get("gradient_clip", None)

    # v2: separate smoke/full output dirs
    suffix = "smoke" if smoke else "full"
    od = Path("results/external_baselines/crispr_net_current_formal_v2") / suffix
    od.mkdir(parents=True, exist_ok=True)
    ckpt_dir = od / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)

    if args.export_only:
        bp = ckpt_dir / "best.pt"
        if not bp.exists(): raise FileNotFoundError(str(bp))
        ck = torch.load(bp, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        check_eval_procedure(str(bp), "best", require_exists=True)
        print("Exporting...")
        df_out, smr = export(model, te_ld, dev,
                             te_df["source_row"].to_numpy(np.int64),
                             te_df["sgRNA_type"].to_numpy(str))
        df_out.to_csv(od / "test_predictions.csv", index=False)
        (od / "export_summary.json").write_text(json.dumps(smr, indent=2))
        print(f"Exported {len(df_out)} rows")
        report_metrics(smr["auroc"], smr["auprc"], sm)
        return

    epochs = 1 if smoke else tc.get("epochs", 30)
    patience = tc.get("early_stop_patience", 5)
    min_delta = tc.get("early_stop_min_delta", 1e-5)
    best_apr = -1.0; best_ep = 0; log = []
    stale = 0
    t0 = time.time()
    status = "completed"

    for ep in range(1, epochs + 1):
        tl = train_ep(model, tr_ld, opt, crit, dev, gc)
        vm, _, _ = evaluate(model, vl_ld, dev)
        log.append({"epoch": ep, "train_loss": tl, "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]})
        print(f"Epoch {ep:3d}/{epochs} | loss={tl:.4f} | val AUROC={vm['auroc']:.4f} | val AUPRC={vm['auprc']:.4f}")

        if vm["auprc"] > best_apr + min_delta:
            best_apr = vm["auprc"]; best_ep = ep; stale = 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(),
                        "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]}, ckpt_dir / "best.pt")
        else:
            stale += 1

        torch.save({"epoch": ep, "model_state_dict": model.state_dict(),
                    "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]}, ckpt_dir / "last.pt")

        if not smoke and stale >= patience:
            print(f"Early stop at epoch {ep}: no AUPRC improvement > {min_delta} for {patience} epochs")
            status = "early_stopped"
            break

    tt = time.time() - t0
    print(f"{status}. best epoch={best_ep}, val AUPRC={best_apr:.6f}, time={tt:.0f}s")

    if best_apr <= 0:
        raise RuntimeError("best_apr <= 0; training did not produce a valid checkpoint")

    bp = ckpt_dir / "best.pt"
    check_eval_procedure(str(bp), "best", require_exists=True)
    model.load_state_dict(torch.load(bp, map_location=dev, weights_only=False)["model_state_dict"])
    df_out, smr = export(model, te_ld, dev, te_df["source_row"].to_numpy(np.int64), te_df["sgRNA_type"].to_numpy(str))
    smr.update({"model_id": cfg.get("model_id",""), "use_rnafm": False,
                "split_mode": sm, "debug_subset": smoke, "best_epoch": best_ep,
                "best_val_auprc": best_apr, "total_train_seconds": tt,
                "checkpoint_type_for_test": "best", "n_params": npar,
                "status": status,
                "output_contract": "model_returns_logits; export_pred_is_sigmoid_probability"})
    pd.DataFrame(log).to_csv(od / "training_log.csv", index=False)
    (od / "summary.json").write_text(json.dumps(smr, indent=2))
    df_out.to_csv(od / "test_predictions.csv", index=False)
    print(f"\n=== Test ===")
    for k in ["n_predictions","auroc","auprc","ses","f1","mcc"]:
        print(f"  {k}: {smr[k]}")
    report_metrics(smr["auroc"], smr["auprc"], sm)


if __name__ == "__main__":
    main()
