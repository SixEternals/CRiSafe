"""
Protocol: [use_rnafm=false, use_dna_fm=true, split_mode=sgrna_safe]
Test export: best.pt → test_predictions.csv + export_summary.json.
"""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path: sys.path.insert(0, str(_REPO))
import pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from train_head import MLPHead, _load_cache
from metrics import compute_all_metrics
from utils.guardrails import check_eval_procedure, check_model_config

def _utc(): return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--split_mode", required=True)
    p.add_argument("--eval_batch_size", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    return p.parse_args()

def main():
    args = _parse()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device=="cuda" and torch.cuda.is_available() else "cpu")

    cp = Path(args.checkpoint_path)
    check_eval_procedure(str(cp), checkpoint_type="best", require_exists=True)
    check_model_config({"use_rnafm":False, "split_mode":args.split_mode, "pos_weight":None})
    ck = torch.load(str(cp), map_location="cpu")

    # Load cached test embeddings
    X, y = _load_cache(args.cache_dir, args.split)
    # Load ids + sgRNA_types from cache file
    cache_d = torch.load(str(Path(args.cache_dir)/f"{args.split}.pt"), map_location="cpu", weights_only=False)
    ids_orig = cache_d.get("ids", [f"row_{i}" for i in range(len(y))])
    sgr_orig = cache_d.get("sgRNA_types", [""]*len(y))

    print(f"[export] {args.split}: {len(y)} samples")

    model = MLPHead(input_dim=ck["input_dim"]).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    ds = TensorDataset(X.float(), y)
    ld = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, pin_memory=True)

    preds_ = []; labels_ = []
    t0 = time.monotonic()
    with torch.no_grad():
        for xb, yb in ld:
            labels_.extend(yb.tolist())
            preds_.extend(model(xb.to(device), return_logits=False).squeeze(-1).cpu().tolist())

    elapsed = time.monotonic()-t0; n = len(labels_); sps = n/elapsed if elapsed>0 else 0
    pd.DataFrame({"id":ids_orig[:n],"sgRNA_type":sgr_orig[:n],
                  "label":[int(l) for l in labels_],"pred":preds_,
                  "split":[args.split]*n}).to_csv(out/"test_predictions.csv",index=False)
    print(f"[export] wrote {n} predictions")

    tm = compute_all_metrics(labels_, preds_, split_mode=args.split_mode)
    mv = tm["auroc"]>=0 and tm["auprc"]>=0

    payload = {"generated_at":_utc(),"model_id":"nucleotide_transformer_frozen_current_formal",
               "actual_foundation_model_name":"InstaDeepAI/nucleotide-transformer-500m-human-ref",
               "source_type":"same_formal_split_foundation_model_baseline",
               "checkpoint_path":str(cp),"checkpoint_type_for_test":"best",
               "split":args.split,"split_mode":args.split_mode,"debug_subset":False,
               "n_predictions":n,"metrics_valid":mv,"test_metrics":tm,
               "elapsed_seconds":round(elapsed,1),"samples_per_second":round(sps,1),
               "metrics_research_valid":mv and args.split=="test",
               "status":"completed" if mv else "completed_no_valid_metrics",
               "source_boundary_cn":"Nucleotide Transformer frozen DNA foundation baseline; no RNA-FM/Run/PAM; non-CRISPR-specific; frozen backbone"}
    (out/"export_summary.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False))
    print(f"  AUROC={tm['auroc']:.4f} AUPRC={tm['auprc']:.4f} SES={tm['ses']:.1f} F1={tm['f1']:.4f} MCC={tm['mcc']:.4f}")
    print(f"[export] done. {elapsed:.1f}s, {sps:.0f} samp/s")

if __name__=="__main__":
    main()
