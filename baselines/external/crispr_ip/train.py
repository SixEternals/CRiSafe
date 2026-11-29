"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
CRISPR-IP-current-formal PyTorch reimplementation training.
Checkpoint: validation AUPRC best → best.pt. Also saves last.pt.
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path: sys.path.insert(0, str(_REPO))
import pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from dataset import load_and_split
from model import CRISPRIP
from encoding import collate_fn
from metrics import compute_all_metrics
from utils.guardrails import check_model_config

def _utc(): return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _focal_loss(logits, labels, gamma=2.0):
    ce = nn.functional.cross_entropy(logits, labels.long(), reduction="none")
    p_t = torch.exp(-ce)
    return ((1-p_t)**gamma * ce).mean()

def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", default="crispr_ip_formal")
    p.add_argument("--split_mode", required=True, choices=["sgrna_safe","random","loo"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--pos_weight", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--precomputed_dir", default=None)
    return p.parse_args()

def main():
    args = _parse()
    out = Path(args.output_dir)
    ckpt = out/"checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else args.device)
    print(f"[train] device={device}")

    check_model_config({"use_rnafm": False, "split_mode": args.split_mode, "pos_weight": args.pos_weight})
    debug = args.debug_max_rows is not None

    if args.precomputed_dir:
        precomp = Path(args.precomputed_dir)
        print(f"[train] loading precomputed from {precomp}")
        class PrecompDS(torch.utils.data.Dataset):
            def __init__(self, path):
                d = torch.load(str(path), map_location="cpu", weights_only=False)
                self.x = d["features"]; self.y = d["labels"]
            def __len__(self): return len(self.y)
            def __getitem__(self, i): return self.x[i], self.y[i]
        ds = {n: PrecompDS(precomp/f"{n}.pt") for n in ["train","val","test"]}
        tc = {n: {"observed_positive":int((ds[n].y==1).sum().item()),
                   "unobserved_candidate":int((ds[n].y==0).sum().item())} for n in ["train","val","test"]}
        meta = {"split_mode": args.split_mode, "split_sizes": {k:len(v) for k,v in ds.items()},
                "split_label_counts": tc, "debug_subset": False}
        use_collate = None
    else:
        ds, meta = load_and_split(args.data_path, args.formal_split_json,
                                   max_rows=args.debug_max_rows, allow_debug=debug)
        use_collate = collate_fn

    print(f"[train] splits: {meta['split_sizes']}")
    if meta["split_mode"] != args.split_mode:
        raise RuntimeError(f"split_mode mismatch: {meta['split_mode']!r} vs {args.split_mode!r}")

    model = CRISPRIP().to(device)
    gpu_count = torch.cuda.device_count() if device.type=="cuda" else 0
    if gpu_count >= 2:
        model = nn.DataParallel(model)
        print(f"[train] DataParallel on {gpu_count} GPUs")
    train_ld = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, collate_fn=use_collate)
    val_ld = DataLoader(ds["val"], batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=use_collate)
    loss_fn = lambda l, lab: _focal_loss(l, lab, args.focal_gamma)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auprc = -float("inf")
    best_ep, best_vm = -1, None
    smoke_fb = None
    log_entries = []
    t0 = time.monotonic()

    for ep in range(1, args.epochs+1):
        model.train()
        tl, n = 0.0, 0
        for bi, batch in enumerate(train_ld):
            if args.max_train_batches and bi >= args.max_train_batches: break
            x, y = (batch[0], batch[1]) if isinstance(batch, (list,tuple)) else batch
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            lo = loss_fn(model(x, return_logits=True), y)
            lo.backward(); opt.step()
            tl += lo.item()*len(y); n += len(y)
        tl /= max(n,1)

        model.eval()
        vl, vp = [], []
        with torch.no_grad():
            for bi, batch in enumerate(val_ld):
                x, y = (batch[0], batch[1]) if isinstance(batch, (list,tuple)) else batch
                if args.max_eval_batches and bi >= args.max_eval_batches: break
                vl.extend(y.tolist())
                vp.extend(model(x.to(device), return_logits=False).cpu().tolist())
        try:
            vm = compute_all_metrics(vl, vp, split_mode=args.split_mode)
            va, vp_val = vm["auroc"], vm["auprc"]
        except ValueError:
            va, vp_val = -1.0, -1.0
            vm = {"auroc":-1,"auprc":-1,"ses":-1,"f1":-1,"mcc":-1,"split_mode":args.split_mode}
        log_entries.append({"epoch":ep, "train_loss":round(tl,6), "val_auroc":round(va,6), "val_auprc":round(vp_val,6)})
        print(f"  epoch {ep:3d} | train_loss={tl:.4f} | val_auroc={va:.4f} val_auprc={vp_val:.4f}")

        base = model.module if isinstance(model, nn.DataParallel) else model
        sd = base.state_dict()
        if vp_val >= 0 and vp_val > best_auprc:
            best_auprc, best_ep, best_vm, smoke_fb = vp_val, ep, vm, False
            torch.save({"model_state_dict":sd, "epoch":ep, "val_metrics":vm, "config":vars(args)}, ckpt/"best.pt")
        elif debug and best_ep == -1 and ep == 1:
            best_ep, best_vm, smoke_fb = ep, vm, True
            torch.save({"model_state_dict":sd, "epoch":ep, "val_metrics":vm, "config":vars(args)}, ckpt/"best.pt")
        torch.save({"model_state_dict":sd, "epoch":ep, "val_metrics":vm, "config":vars(args)}, ckpt/"last.pt")

    total = time.monotonic()-t0
    payload = {"run_name":args.run_name, "generated_at":_utc(), "model_id":"crispr_ip_current_formal",
               "source_type":"same_formal_split_local_reimplementation",
               "use_rnafm":False, "split_mode":args.split_mode, "debug_subset":debug,
               "epochs":args.epochs, "best_epoch":best_ep, "best_val_metrics":best_vm,
               "smoke_fallback":smoke_fb, "split_sizes":meta["split_sizes"],
               "split_label_counts":meta["split_label_counts"], "train_seconds":round(total,1),
               "status":"completed_smoke" if smoke_fb else "completed"}
    (out/"training_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    pd.DataFrame(log_entries).to_csv(out/"training_log.csv", index=False)
    print(f"\n[train] done. best_epoch={best_ep}, total_time={total:.0f}s")

if __name__=="__main__":
    main()
