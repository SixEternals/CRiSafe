"""
Protocol: [use_rnafm=false, use_dna_fm=true, freeze_dna_fm=true, split_mode=sgrna_safe]
Train MLP head on frozen NT embeddings. best.pt by val AUPRC.
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path: sys.path.insert(0, str(_REPO))
import pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from metrics import compute_all_metrics
from utils.guardrails import check_model_config

def _utc(): return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

class MLPHead(nn.Module):
    def __init__(self, input_dim=2560, hidden_dims=(512,256,128), dropout=0.3):
        super().__init__()
        layers = []; prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev,h)); layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU()); layers.append(nn.Dropout(dropout)); prev = h
        layers.append(nn.Linear(prev,1)); self.net = nn.Sequential(*layers)
    def forward(self, x, return_logits=True):
        logits = self.net(x)
        return logits if return_logits else torch.sigmoid(logits)

def _focal(logits, labels, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), labels, reduction="none")
    return ((1-torch.exp(-bce))**gamma * bce).mean()

def _load_cache(cache_dir, name):
    d = torch.load(str(Path(cache_dir)/f"{name}.pt"), map_location="cpu", weights_only=False)
    return d["features"], d["labels"]

def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="nt_frozen")
    p.add_argument("--split_mode", required=True, choices=["sgrna_safe","random","loo"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--eval_batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    return p.parse_args()

def main():
    args = _parse()
    out = Path(args.output_dir); ckpt = out/"checkpoints"
    out.mkdir(parents=True, exist_ok=True); ckpt.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else "cpu")
    check_model_config({"use_rnafm":False, "split_mode":args.split_mode, "pos_weight":None})

    # Load cached embeddings
    print("[train] loading cached embeddings...")
    Xt, yt = _load_cache(args.cache_dir, "train")
    Xv, yv = _load_cache(args.cache_dir, "val")
    # Pair features: concat(sg, off, abs_diff, product) — but we already have mean-pooled pair emb
    # For NT, the embedding is already a concatenated pair, so input_dim=1280 (not 2560)
    print(f"[train] train={len(yt)}, val={len(yv)}, dim={Xt.shape[1]}")

    train_ds = TensorDataset(Xt.float(), yt)
    val_ds = TensorDataset(Xv.float(), yv)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = MLPHead(input_dim=Xt.shape[1]).to(device)
    gpu_count = torch.cuda.device_count() if device.type=="cuda" else 0
    if gpu_count >= 2: model = nn.DataParallel(model); print("[train] DataParallel 2 GPUs")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auprc = -float("inf"); best_ep, best_vm = -1, None
    log_entries = []; t0 = time.monotonic()

    for ep in range(1, args.epochs+1):
        model.train(); tl, n = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            lo = _focal(model(x), y, args.focal_gamma)
            lo.backward(); opt.step()
            tl += lo.item()*len(y); n += len(y)
        tl /= max(n,1)

        model.eval(); vl, vp = [], []
        with torch.no_grad():
            for x, y in val_ld:
                vl.extend(y.tolist())
                vp.extend(model(x.to(device), return_logits=False).squeeze(-1).cpu().tolist())
        try:
            vm = compute_all_metrics(vl, vp, split_mode=args.split_mode)
            va, vp_val = vm["auroc"], vm["auprc"]
        except ValueError:
            va, vp_val = -1.0, -1.0
            vm = {"auroc":-1,"auprc":-1,"ses":-1,"f1":-1,"mcc":-1}
        log_entries.append({"epoch":ep, "train_loss":round(tl,6), "val_auroc":round(va,6), "val_auprc":round(vp_val,6)})
        print(f"  epoch {ep:3d} | train_loss={tl:.4f} | val_auroc={va:.4f} val_auprc={vp_val:.4f}")

        base = model.module if isinstance(model, nn.DataParallel) else model
        sd = base.state_dict()
        if vp_val >= 0 and vp_val > best_auprc:
            best_auprc, best_ep, best_vm = vp_val, ep, vm
            torch.save({"model_state_dict":sd, "epoch":ep, "val_metrics":vm, "input_dim":Xt.shape[1]}, ckpt/"best.pt")
        torch.save({"model_state_dict":sd, "epoch":ep, "val_metrics":vm, "input_dim":Xt.shape[1]}, ckpt/"last.pt")

    total = time.monotonic()-t0
    payload = {"run_name":args.run_name,"generated_at":_utc(),"model_id":"nucleotide_transformer_frozen_current_formal",
               "actual_foundation_model_name":"InstaDeepAI/nucleotide-transformer-500m-human-ref",
               "source_type":"same_formal_split_foundation_model_baseline",
               "use_rnafm":False,"use_dna_fm":True,"freeze_dna_fm":True,"split_mode":args.split_mode,
               "epochs":args.epochs,"best_epoch":best_ep,"best_val_metrics":best_vm,
               "n_frozen_params":480400000,"n_trainable_params":sum(p.numel() for p in model.parameters()),
               "train_seconds":round(total,1),"status":"completed"}
    (out/"training_summary.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    pd.DataFrame(log_entries).to_csv(out/"training_log.csv",index=False)
    print(f"\n[train] done. best_epoch={best_ep}, total_time={total:.0f}s")

if __name__=="__main__":
    main()
