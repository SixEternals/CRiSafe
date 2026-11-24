#!/usr/bin/env python3
"""Train AttenToCrispr-current-formal v2. DDP dual-GPU with proper early-stop broadcast.
Protocol: [use_rnafm=false, split_mode=sgrna_safe, seed=42]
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
from model import AttenToCrisprModel


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ses(auc, apr): return auc * apr / 0.60 * 100.0


class MemmapDataset(Dataset):
    def __init__(self, data_dir, split_name):
        d = Path(data_dir)
        self.X = np.load(d / f"X_{split_name}.npy", mmap_mode='r')
        self.y = np.load(d / f"y_{split_name}.npy")
        self.rids = np.load(d / f"rids_{split_name}.npy")
        self.sgrs = np.load(d / f"sgrs_{split_name}.npy", allow_pickle=True)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i].copy()).long(),
                torch.tensor(self.y[i], dtype=torch.long),
                torch.tensor(self.rids[i]), str(self.sgrs[i]))


def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank(); torch.cuda.set_device(rank)
    return rank, dist.get_world_size()


def cleanup_ddp():
    if dist.is_initialized(): dist.destroy_process_group()


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); preds, labs = [], []
    for x, y, *_ in loader:
        logits = model(x.to(dev)); probs = torch.softmax(logits, dim=1)[:, 1]
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    return {"auroc": float(roc_auc_score(lb, pr)), "auprc": float(average_precision_score(lb, pr))}, pr, lb


@torch.no_grad()
def export(model, loader, dev):
    model.eval(); preds, labs, ids, sgs = [], [], [], []
    for x, y, ri, sg in loader:
        logits = model(x.to(dev)); probs = torch.softmax(logits, dim=1)[:, 1]
        preds.append(probs.cpu().numpy()); labs.append(y.numpy())
        ids.append(ri.numpy()); sgs.extend(sg)
    pr = np.concatenate(preds); lb = np.concatenate(labs)
    ri = np.concatenate(ids); sg = np.array(sgs)
    n_pos = int(lb.sum()); n = len(pr)
    auroc = float(roc_auc_score(lb, pr)); auprc = float(average_precision_score(lb, pr))
    f1 = float(f1_score(lb, (pr >= 0.5).astype(int)))
    mcc = float(matthews_corrcoef(lb, (pr >= 0.5).astype(int)))
    is_full = (n == 954326 and n_pos == 3057 and (n - n_pos) == 951269)
    valid = bool(is_full and n_pos > 0 and n_pos < n and np.isfinite(pr).all())
    df = pd.DataFrame({"id": ri, "sgRNA_type": sg, "label": lb.astype(int), "pred": pr.astype(float)})
    return df, {"n_predictions": n, "observed_positive": n_pos, "unobserved_candidate": n - n_pos,
                "positive_rate": float(n_pos / n), "auroc": auroc, "auprc": auprc,
                "ses": ses(auroc, auprc), "f1": f1, "mcc": mcc, "metrics_research_valid": valid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f: cfg = yaml.safe_load(f)

    rank, world_size = setup_ddp()
    dev = torch.device(f"cuda:{rank}"); is_main = (rank == 0)

    check_model_config(cfg)
    seed = cfg.get("training", {}).get("seed", 42)
    set_seed(seed)
    sm = cfg["split_mode"]
    tc = cfg.get("training", {}); bs = tc.get("batch_size", 2048)
    smoke = args.smoke

    # v2 paths — precomputed from v1 (no re-encoding needed)
    data_dir = "results/external_baselines/attentocrispr_current_formal_v1/precomputed"
    out_base = Path("results/external_baselines/attentocrispr_current_formal_v2")

    train_ds = MemmapDataset(data_dir, "train"); val_ds = MemmapDataset(data_dir, "val")
    te_ds = MemmapDataset(data_dir, "test")
    if smoke:
        train_ds.X = train_ds.X[:8000]; train_ds.y = train_ds.y[:8000]
        val_ds.X = val_ds.X[:4000]; val_ds.y = val_ds.y[:4000]
        te_ds.X = te_ds.X[:4000]; te_ds.y = te_ds.y[:4000]
    if is_main: print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(te_ds)}")

    tr_sampler = DistributedSampler(train_ds, shuffle=True)
    tr_ld = DataLoader(train_ds, bs, sampler=tr_sampler, num_workers=4, pin_memory=True, drop_last=True)
    vl_ld = DataLoader(val_ds, bs * 2, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(te_ds, bs * 2, shuffle=False, num_workers=4, pin_memory=True)

    model = AttenToCrisprModel(d_model=tc.get("d_model", 128), n_layers=tc.get("n_layers", 3),
                               n_heads=tc.get("n_heads", 8), dropout=tc.get("dropout", 0.1)).to(dev)
    model = DDP(model, device_ids=[rank])
    npar = sum(p.numel() for p in model.parameters())
    if is_main: print(f"Params: {npar:,} | batch={bs} | GPUs={world_size} | seed={seed}")

    crit = nn.CrossEntropyLoss()
    lr = tc.get("lr", 1e-3); wd = tc.get("weight_decay", 1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gc = tc.get("gradient_clip", None)

    suffix = "smoke" if smoke else "full"
    od = out_base / suffix; od.mkdir(parents=True, exist_ok=True)
    ckpt_dir = od / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)

    if args.export_only:
        bp = ckpt_dir / "best.pt"
        ck = torch.load(bp, map_location=dev, weights_only=False)
        model.module.load_state_dict(ck["model_state_dict"])
        dist.barrier()
        if is_main:
            check_eval_procedure(str(bp), "best", require_exists=True)
            df_out, smr = export(model.module, te_ld, dev)
            df_out.to_csv(od / "test_predictions.csv", index=False)
            (od / "export_summary.json").write_text(json.dumps(smr, indent=2))
            print(f"Exported {len(df_out)} rows"); report_metrics(smr["auroc"], smr["auprc"], sm)
        dist.barrier(); cleanup_ddp(); return

    epochs = 1 if smoke else tc.get("epochs", 30)
    patience = tc.get("early_stop_patience", 5); min_delta = tc.get("early_stop_min_delta", 1e-5)
    best_apr = -1.0; best_ep = 0; stale = 0; t0 = time.time()
    status = torch.tensor([0], dtype=torch.int, device=dev)  # 0=completed, 1=early_stopped
    should_stop = torch.tensor([0], dtype=torch.int, device=dev)

    for ep in range(1, epochs + 1):
        tr_sampler.set_epoch(ep)
        model.train(); tot = 0.0
        for x, y, *_ in tr_ld:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward()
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
            else:
                stale += 1
            torch.save({"epoch": ep, "model_state_dict": model.module.state_dict(),
                        "val_auroc": vm["auroc"], "val_auprc": vm["auprc"]}, ckpt_dir / "last.pt")

        # Broadcast should_stop and status to ALL ranks
        if is_main and stale >= patience and not smoke:
            should_stop[0] = 1; status[0] = 1
        dist.broadcast(should_stop, src=0)
        dist.broadcast(status, src=0)
        dist.barrier()
        if should_stop.item() == 1:
            if is_main: print(f"Early stop epoch {ep}")
            break

    tt = time.time() - t0
    dist.barrier()

    # Broadcast best_ep/best_apr from rank0 to all
    best_apr_t = torch.tensor([best_apr], device=dev)
    best_ep_t = torch.tensor([best_ep], device=dev)
    dist.broadcast(best_apr_t, src=0); dist.broadcast(best_ep_t, src=0)

    if is_main:
        final_status = "early_stopped" if status.item() == 1 else "completed"
        print(f"{final_status}. best epoch={best_ep_t.item()}, val AUPRC={best_apr_t.item():.6f}, time={tt:.0f}s")
        bp = ckpt_dir / "best.pt"; check_eval_procedure(str(bp), "best", require_exists=True)
        ck = torch.load(bp, map_location=dev, weights_only=False)
        model.module.load_state_dict(ck["model_state_dict"])
        df_out, smr = export(model.module, te_ld, dev)
        smr.update({"model_id": cfg.get("model_id",""), "use_rnafm": False, "split_mode": sm,
                    "seed": seed, "debug_subset": smoke, "best_epoch": int(best_ep_t.item()),
                    "best_val_auprc": float(best_apr_t.item()),
                    "total_train_seconds": tt, "checkpoint_type_for_test": "best", "n_params": npar,
                    "status": final_status, "ddp_world_size": world_size,
                    "output_contract": "model_returns_2class_logits;_export_pred_is_softmax1"})
        (od / "summary.json").write_text(json.dumps(smr, indent=2))
        df_out.to_csv(od / "test_predictions.csv", index=False)
        print(f"\n=== Test ===")
        for k in ["n_predictions","auroc","auprc","ses","f1","mcc"]: print(f"  {k}: {smr[k]}")
        report_metrics(smr["auroc"], smr["auprc"], sm)
    dist.barrier(); cleanup_ddp()


if __name__ == "__main__":
    main()
