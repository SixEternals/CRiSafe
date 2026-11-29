#!/usr/bin/env python3
"""Train CRISPR-BERT-current-formal on CCLMoff sgrna_safe split.
Protocol: [use_rnafm=false, split_mode=sgrna_safe, seed=42]
Uses pre-computed encodings for speed + DDP dual-GPU.
"""
from __future__ import annotations
import argparse, json, os, random, sys, time, yaml
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.metrics import (average_precision_score, f1_score,
                              matthews_corrcoef, roc_auc_score)
from torch.utils.data import DataLoader, Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from utils.guardrails import check_eval_procedure, check_model_config, report_metrics
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CRISPRBertModel


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def ses(auc, apr): return auc * apr / 0.60 * 100.0


class PrecomputedDataset(Dataset):
    def __init__(self, data_dir, split_name):
        d = Path(data_dir)
        self.X = np.load(d / f"X_{split_name}.npy", mmap_mode='r')
        self.B = np.load(d / f"B_{split_name}.npy", mmap_mode='r')
        self.S = np.load(d / f"S_{split_name}.npy", mmap_mode='r')
        self.y = np.load(d / f"y_{split_name}.npy")
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i].copy()).float(),
                torch.from_numpy(self.B[i].copy()).long(),
                torch.from_numpy(self.S[i].copy()).long(),
                torch.tensor(self.y[i], dtype=torch.long))


def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank(); torch.cuda.set_device(rank)
    return rank, dist.get_world_size()


def cleanup_ddp():
    if dist.is_initialized(): dist.destroy_process_group()


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); preds, labs = [], []
    for x, b, s, y in loader:
        logits = model(x.to(dev), b.to(dev), s.to(dev))
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    return {"auroc": float(roc_auc_score(lb, pr)), "auprc": float(average_precision_score(lb, pr))}, pr, lb


@torch.no_grad()
def export(model, loader, dev):
    model.eval(); preds, labs = [], []
    for x, b, s, y in loader:
        logits = model(x.to(dev), b.to(dev), s.to(dev))
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    n_pos = int(lb.sum()); n = len(pr)
    auroc = float(roc_auc_score(lb, pr)); auprc = float(average_precision_score(lb, pr))
    f1 = float(f1_score(lb, (pr >= 0.5).astype(int)))
    mcc = float(matthews_corrcoef(lb, (pr >= 0.5).astype(int)))
    is_full = (n == 954326 and n_pos == 3057 and (n - n_pos) == 951269)
    valid = bool(is_full and n_pos > 0 and n_pos < n and np.isfinite(pr).all())
    return {"n_predictions": n, "observed_positive": n_pos, "unobserved_candidate": n - n_pos,
            "positive_rate": float(n_pos / n), "auroc": auroc, "auprc": auprc,
            "ses": ses(auroc, auprc), "f1": f1, "mcc": mcc, "metrics_research_valid": valid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f: cfg = yaml.safe_load(f)

    rank, world_size = setup_ddp(); dev = torch.device(f"cuda:{rank}"); is_main = (rank == 0)
    check_model_config(cfg)
    seed = cfg.get("training", {}).get("seed", 42); set_seed(seed)
    sm = cfg["split_mode"]; tc = cfg.get("training", {}); bs = tc.get("batch_size", 1024)
    smoke = args.smoke
    data_dir = "results/external_baselines/crispr_bert_current_formal_v1/precomputed"

    train_ds = PrecomputedDataset(data_dir, "train")
    val_ds = PrecomputedDataset(data_dir, "val"); te_ds = PrecomputedDataset(data_dir, "test")
    if smoke:
        train_ds.X = train_ds.X[:8000]; train_ds.y = train_ds.y[:8000]
        val_ds.X = val_ds.X[:4000]; val_ds.y = val_ds.y[:4000]
        te_ds.X = te_ds.X[:4000]; te_ds.y = te_ds.y[:4000]
    if is_main: print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(te_ds)}")

    tr_sampler = DistributedSampler(train_ds, shuffle=True)
    tr_ld = DataLoader(train_ds, bs, sampler=tr_sampler, num_workers=4, pin_memory=True, drop_last=True)
    vl_ld = DataLoader(val_ds, bs * 2, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(te_ds, bs * 2, shuffle=False, num_workers=4, pin_memory=True)

    model = CRISPRBertModel().to(dev); model = DDP(model, device_ids=[rank])
    npar = sum(p.numel() for p in model.parameters())
    if is_main: print(f"Params: {npar:,} | batch={bs} | GPUs={world_size} | seed={seed}")

    crit = nn.CrossEntropyLoss()
    lr = tc.get("lr", 1e-4); wd = tc.get("weight_decay", 1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gc = tc.get("gradient_clip", None)
    suffix = "smoke" if smoke else "full"
    od = Path("results/external_baselines/crispr_bert_current_formal_v1") / suffix
    od.mkdir(parents=True, exist_ok=True); ckpt_dir = od / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)

    if args.export_only:
        bp = ckpt_dir / "best.pt"
        ck = torch.load(bp, map_location=dev, weights_only=False)
        model.module.load_state_dict(ck["model_state_dict"])
        dist.barrier()
        if is_main:
            check_eval_procedure(str(bp), "best", require_exists=True)
            smr = export(model.module, te_ld, dev)
            (od / "export_summary.json").write_text(json.dumps(smr, indent=2))
            print(f"Exported {smr['n_predictions']} rows"); report_metrics(smr["auroc"], smr["auprc"], sm)
        dist.barrier(); cleanup_ddp(); return

    epochs = 1 if smoke else tc.get("epochs", 30)
    patience = tc.get("early_stop_patience", 5); min_delta = tc.get("early_stop_min_delta", 1e-5)
    best_apr = -1.0; best_ep = 0; stale = 0; t0 = time.time()
    should_stop = torch.tensor([0], dtype=torch.int, device=dev)
    status_t = torch.tensor([0], dtype=torch.int, device=dev)

    for ep in range(1, epochs + 1):
        tr_sampler.set_epoch(ep)
        model.train(); tot = 0.0
        for x, b, s, y in tr_ld:
            x, b, s, y = x.to(dev), b.to(dev), s.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x, b, s), y); loss.backward()
            if gc: nn.utils.clip_grad_norm_(model.parameters(), gc)
            opt.step(); tot += loss.item() * x.size(0)
        tl = tot / len(tr_ld.dataset)
        vm, _, _ = evaluate(model.module, vl_ld, dev)
        if is_main:
            print(f"Epoch {ep:3d}/{epochs} | loss={tl:.4f} | val AUROC={vm['auroc']:.4f} | val AUPRC={vm['auprc']:.4f}")
            if vm["auprc"] > best_apr + min_delta:
                best_apr = vm["auprc"]; best_ep = ep; stale = 0
                torch.save({"epoch": ep, "model_state_dict": model.module.state_dict(),
                            "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]}, ckpt_dir / "best.pt")
            else: stale += 1
            torch.save({"epoch": ep, "model_state_dict": model.module.state_dict(),
                        "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]}, ckpt_dir / "last.pt")
        if is_main and stale >= patience and not smoke:
            should_stop[0] = 1; status_t[0] = 1
        dist.broadcast(should_stop, src=0); dist.broadcast(status_t, src=0)
        dist.barrier()
        if should_stop.item() == 1:
            if is_main: print(f"Early stop epoch {ep}"); break

    tt = time.time() - t0; dist.barrier()
    best_apr_t = torch.tensor([best_apr], device=dev); best_ep_t = torch.tensor([best_ep], device=dev)
    dist.broadcast(best_apr_t, src=0); dist.broadcast(best_ep_t, src=0)

    if is_main:
        final_status = "early_stopped" if status_t.item() == 1 else "completed"
        print(f"{final_status}. best epoch={best_ep_t.item()}, val AUPRC={best_apr_t.item():.6f}, time={tt:.0f}s")
        bp = ckpt_dir / "best.pt"; check_eval_procedure(str(bp), "best", require_exists=True)
        ck = torch.load(bp, map_location=dev, weights_only=False)
        model.module.load_state_dict(ck["model_state_dict"])
        smr = export(model.module, te_ld, dev)
        smr.update({"model_id": cfg.get("model_id",""), "use_rnafm": False, "split_mode": sm,
                    "seed": seed, "debug_subset": smoke, "best_epoch": int(best_ep_t.item()),
                    "best_val_auprc": float(best_apr_t.item()), "total_train_seconds": tt,
                    "checkpoint_type_for_test": "best", "n_params": npar,
                    "status": final_status, "ddp_world_size": world_size,
                    "output_contract": "model_returns_2class_logits;_export_pred_is_softmax1"})
        (od / "summary.json").write_text(json.dumps(smr, indent=2))
        print(f"\n=== Test ===")
        for k in ["n_predictions","auroc","auprc","ses","f1","mcc"]: print(f"  {k}: {smr[k]}")
        report_metrics(smr["auroc"], smr["auprc"], sm)
    dist.barrier(); cleanup_ddp()


if __name__ == "__main__": main()
