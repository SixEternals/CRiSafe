#!/usr/bin/env python3
"""Pre-compute CRISPR-BERT encodings to numpy arrays."""
import argparse, json, sys, time, yaml
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from datasets.cclmoff_dataset import load_cclmoff_dataframe
from utils.guardrails import check_model_config
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding import encode_crispr_bert

def formal_group_json_split(labels, group_labels, split_cfg):
    sp = Path(split_cfg["formal_split_json"])
    p = json.loads(sp.read_text())
    gs = {n: set(str(x) for x in p["splits"][n]["sgRNA_types"]) for n in ("train","val","test")}
    idx = np.arange(len(labels), dtype=np.int64)
    return {n: idx[np.isin(group_labels.astype(str), sorted(gs[n]))] for n in ("train","val","test")}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); args = ap.parse_args()
    with open(args.config) as f: cfg = yaml.safe_load(f)
    check_model_config(cfg)
    assert cfg["split_mode"] == "sgrna_safe"
    sc = cfg["split"]; assert sc["strategy"] == "formal_group_json"
    df = load_cclmoff_dataframe(cfg["data"]["cclmoff_csv"])
    lbs = df["label"].to_numpy(np.int64); grp = df[cfg["data"]["group_column"]].to_numpy(str)
    si = formal_group_json_split(lbs, grp, sc)
    out_dir = Path("results/external_baselines/crispr_bert_current_formal_v1/precomputed")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for split_name in ("train","val","test"):
        idx_arr = si[split_name]; pdf = df.iloc[idx_arr]; n = len(pdf)
        print(f"Encoding {split_name}: {n} samples...", flush=True, end=""); t0 = time.time()
        X = np.zeros((n, 26, 7), dtype=np.float32)
        B = np.zeros((n, 26), dtype=np.int64); S = np.zeros((n, 26), dtype=np.int64)
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            row = pdf.iloc[i]
            xm, bi, seg = encode_crispr_bert(str(row["sgRNA_seq"]), str(row["off_seq"]))
            X[i] = xm; B[i] = bi; S[i] = seg; y[i] = int(row["label"])
        np.save(out_dir / f"X_{split_name}.npy", X); np.save(out_dir / f"B_{split_name}.npy", B)
        np.save(out_dir / f"S_{split_name}.npy", S); np.save(out_dir / f"y_{split_name}.npy", y)
        meta[f"{split_name}_n"] = n; meta[f"{split_name}_pos"] = int(y.sum())
        print(f" {time.time()-t0:.0f}s")
    assert meta["test_n"] == 954326 and meta["test_pos"] == 3057
    meta["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"✅ {out_dir}")

if __name__ == "__main__": main()
