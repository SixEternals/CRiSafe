"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
CRISPR-IP-current-formal test export: best.pt → test_predictions.csv + export_summary.json.
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path: sys.path.insert(0, str(_REPO))
import pandas as pd, torch
from torch.utils.data import DataLoader
from dataset import load_and_split
from model import CRISPRIP
from encoding import collate_fn
from metrics import compute_all_metrics
from utils.guardrails import check_eval_procedure, check_model_config

def _utc(): return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test", choices=["test","val","train"])
    p.add_argument("--split_mode", required=True)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--debug_max_rows", type=int, default=None)
    p.add_argument("--device", default="cuda")
    return p.parse_args()

def main():
    args = _parse()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else args.device)

    cp = Path(args.checkpoint_path)
    check_eval_procedure(str(cp), checkpoint_type="best", require_exists=True)
    check_model_config({"use_rnafm": False, "split_mode": args.split_mode, "pos_weight": None})
    ck = torch.load(str(cp), map_location="cpu")

    debug = args.debug_max_rows is not None
    ds, meta = load_and_split(args.data_path, args.formal_split_json,
                               max_rows=args.debug_max_rows, allow_debug=debug)
    if meta["split_mode"] != args.split_mode: raise RuntimeError("split_mode mismatch")
    d = ds[args.split]
    print(f"[export] {args.split}: {len(d)} samples, debug={debug}")

    model = CRISPRIP().to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    ld = DataLoader(d, batch_size=args.eval_batch_size, shuffle=False,
                    num_workers=4, pin_memory=True, collate_fn=collate_fn)
    ids_, sgr_, labels_, preds_ = [], [], [], []
    t0 = time.monotonic()
    with torch.no_grad():
        for bi, (x, y, ids, sgrnas) in enumerate(ld):
            if args.max_eval_batches and bi >= args.max_eval_batches: break
            probs = model(x.to(device), return_logits=False).cpu().tolist()
            ids_.extend(ids); sgr_.extend(sgrnas); labels_.extend(y.tolist()); preds_.extend(probs)

    elapsed = time.monotonic()-t0; n = len(labels_); sps = n/elapsed if elapsed>0 else 0
    pd.DataFrame({"id":ids_,"sgRNA_type":sgr_,"label":[int(l) for l in labels_],
                  "pred":preds_,"split":[args.split]*n}).to_csv(out/"test_predictions.csv", index=False)
    print(f"[export] wrote {n} predictions")

    mv, tm, warn = False, None, None
    try:
        tm = compute_all_metrics(labels_, preds_, split_mode=args.split_mode)
        mv = tm["auroc"]>=0 and tm["auprc"]>=0
    except ValueError as e:
        if debug: warn = str(e)
        else: raise

    payload = {"generated_at":_utc(), "model_id":"crispr_ip_current_formal",
               "source_type":"same_formal_split_local_reimplementation",
               "checkpoint_path":str(cp), "split":args.split, "split_mode":args.split_mode,
               "debug_subset":debug, "n_predictions":n, "metrics_valid":mv,
               "test_metrics":tm, "elapsed_seconds":round(elapsed,1),
               "samples_per_second":round(sps,1), "split_sizes":meta["split_sizes"],
               "split_label_counts":meta["split_label_counts"], "warning":warn,
               "metrics_research_valid": mv and not debug and args.split=="test",
               "status":"completed" if mv else "completed_debug_no_valid_metrics",
               "source_boundary":"CRISPR-IP-style PyTorch re-implementation, not the official TensorFlow checkpoint; published scores are not mixed in."}
    (out/"export_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    if mv: print(f"  AUROC={tm['auroc']:.4f} AUPRC={tm['auprc']:.4f} SES={tm['ses']:.1f} F1={tm['f1']:.4f} MCC={tm['mcc']:.4f}")
    print(f"[export] done. {elapsed:.1f}s, {sps:.0f} samp/s")

if __name__=="__main__":
    main()
