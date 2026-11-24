"""
Protocol: [use_rnafm=false (NO RNA-FM), split_mode=sgrna_safe, pos_weight<=50]
Transformer/DNT-like local baseline training. NOT CRISPR-DNT official model.
"""

from __future__ import annotations

import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_and_split, PairDataset, collate_fn
from model import TransformerClassifier
from metrics import compute_all_metrics
from utils.guardrails import check_model_config

def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _focal_loss(logits, labels, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), labels, reduction="none")
    return ((1 - torch.exp(-bce)) ** gamma * bce).mean()

def _parse_args():
    p = argparse.ArgumentParser(description="Transformer local baseline training")
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="transformer_baseline")
    p.add_argument("--split_mode", required=True, choices=["sgrna_safe","random","loo"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--loss_type", default="focal", choices=["focal","bce"])
    p.add_argument("--pos_weight", type=float, default=None)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--use_data_parallel", action="store_true")
    p.add_argument("--precomputed_dir", default=None, help="Dir with train.pt/val.pt/test.pt")
    return p.parse_args()

def main():
    args = _parse_args()
    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else args.device)
    gpu_count = torch.cuda.device_count() if device.type=="cuda" else 0
    print(f"[train] device={device}, gpus={gpu_count}")

    check_model_config({"use_rnafm": False, "split_mode": args.split_mode, "pos_weight": args.pos_weight})

    debug_subset = args.debug_max_rows is not None

    if args.precomputed_dir:
        precomp = Path(args.precomputed_dir)
        print(f"[train] loading precomputed encoding from {precomp}")
        class PrecompDataset(torch.utils.data.Dataset):
            def __init__(self, path):
                d = torch.load(str(path), map_location="cpu", weights_only=False)
                self.x = d["features"]; self.y = d["labels"]
            def __len__(self): return len(self.y)
            def __getitem__(self, i): return self.x[i], self.y[i]
        datasets = {n: PrecompDataset(precomp/f"{n}.pt") for n in ["train","val","test"]}
        tc = {}
        for n in ["train","val","test"]:
            ds = datasets[n]; tc[n] = {"observed_positive": int((ds.y==1).sum().item()),
                                        "unobserved_candidate": int((ds.y==0).sum().item())}
        meta = {"split_mode": args.split_mode, "split_sizes": {k:len(v) for k,v in datasets.items()},
                "split_label_counts": tc, "debug_subset": False}
        collate = None  # use default tensor collate
    else:
        datasets, meta = load_and_split(args.data_path, args.formal_split_json,
                                         max_rows=args.debug_max_rows, allow_debug_subset=debug_subset)
        collate = collate_fn

    print(f"[train] splits: {meta['split_sizes']}")
    if meta["split_mode"] != args.split_mode:
        raise RuntimeError(f"split_mode mismatch: JSON={meta['split_mode']!r} vs CLI={args.split_mode!r}")

    model = TransformerClassifier(
        feature_dim=10, d_model=args.d_model, nhead=args.nhead,
        num_layers=args.num_layers, dropout=0.2,
    ).to(device)
    if args.use_data_parallel and gpu_count >= 2:
        model = nn.DataParallel(model)
        print("[train] DataParallel enabled")

    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, collate_fn=collate)
    val_loader = DataLoader(datasets["val"], batch_size=args.eval_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

    loss_fn = _focal_loss if args.loss_type=="focal" else nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.pos_weight], device=device) if args.pos_weight else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auprc = -float("inf")
    best_epoch, best_val_metrics, smoke_fallback = -1, None, None
    log_entries = []
    t0 = time.monotonic()

    for epoch in range(1, args.epochs+1):
        model.train()
        train_loss, n_train = 0.0, 0
        for bi, batch in enumerate(train_loader):
            x, y = (batch[0], batch[1]) if isinstance(batch, (list,tuple)) else (batch, batch)
            if args.max_train_batches and bi >= args.max_train_batches: break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x, return_logits=True), y)
            loss.backward(); optimizer.step()
            train_loss += loss.item()*len(y); n_train += len(y)
        train_loss /= max(n_train,1)

        model.eval()
        val_labels, val_preds = [], []
        with torch.no_grad():
            for bi, batch in enumerate(val_loader):
                x, y = (batch[0], batch[1]) if isinstance(batch, (list,tuple)) else (batch, batch)
                if args.max_eval_batches and bi >= args.max_eval_batches: break
                val_labels.extend(y.tolist())
                val_preds.extend(model(x.to(device), return_logits=False).squeeze(-1).cpu().tolist())

        try:
            vm = compute_all_metrics(val_labels, val_preds, split_mode=args.split_mode)
            va, vp = vm["auroc"], vm["auprc"]
        except ValueError:
            va, vp = -1.0, -1.0
            vm = {"auroc":-1.0,"auprc":-1.0,"ses":-1.0,"f1":-1.0,"mcc":-1.0}

        log_entries.append({"epoch":epoch,"train_loss":round(train_loss,6),
                            "val_auroc":round(va,6),"val_auprc":round(vp,6)})
        print(f"  epoch {epoch:3d} | train_loss={train_loss:.4f} | val_auroc={va:.4f} val_auprc={vp:.4f}")

        base = model.module if isinstance(model,nn.DataParallel) else model
        sd = base.state_dict()
        if vp >= 0.0 and vp > best_val_auprc:
            best_val_auprc, best_epoch, best_val_metrics, smoke_fallback = vp, epoch, vm, False
            torch.save({"model_state_dict":sd,"epoch":epoch,"val_metrics":vm,"config":vars(args)}, ckpt_dir/"best.pt")
        elif debug_subset and best_epoch == -1 and epoch == 1:
            best_epoch, best_val_metrics, smoke_fallback = epoch, vm, True
            torch.save({"model_state_dict":sd,"epoch":epoch,"val_metrics":vm,"config":vars(args)}, ckpt_dir/"best.pt")
        torch.save({"model_state_dict":sd,"epoch":epoch,"val_metrics":vm,"config":vars(args)}, ckpt_dir/"last.pt")

    total_sec = time.monotonic()-t0
    payload = {"run_name":args.run_name,"generated_at":_utc_now(),
               "model_id":"local_transformer_dnt_like",
               "source_type":"same_formal_split_local_reimplementation",
               "use_rnafm":False,"split_mode":args.split_mode,"debug_subset":debug_subset,
               "epochs":args.epochs,"best_epoch":best_epoch,"best_val_metrics":best_val_metrics,
               "smoke_fallback":smoke_fallback,
               "split_sizes":meta["split_sizes"],"split_label_counts":meta["split_label_counts"],
               "train_seconds":round(total_sec,1),"gpu_count":gpu_count,
               "status":"completed_smoke" if smoke_fallback else "completed"}
    (output_dir/"training_summary.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    pd.DataFrame(log_entries).to_csv(output_dir/"training_log.csv",index=False)
    print(f"\n[train] done. best_epoch={best_epoch}, total_time={total_sec:.0f}s")

if __name__=="__main__":
    main()
