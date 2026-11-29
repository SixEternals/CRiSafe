"""Precompute pair encoding for all splits → .pt files, skipping CPU encoding bottleneck."""
import sys, time
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch, torch.nn as nn
from torch.utils.data import DataLoader
from dataset import load_and_split, collate_fn

def main():
    csv_path = "data/cclmoff/09212024_CCLMoff_dataset.csv"
    json_path = "formal_split_bl5_seed42.json"
    out_dir = Path("others/external_baselines/local_transformer_dnt_like/precomputed")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[precompute] loading data...")
    datasets, meta = load_and_split(csv_path, json_path, allow_debug_subset=False)
    print(f"[precompute] splits: {meta['split_sizes']}")

    for name in ["train", "val", "test"]:
        ds = datasets[name]
        loader = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=8, collate_fn=collate_fn)

        all_x, all_y, all_ids, all_sgr = [], [], [], []
        n = len(ds)
        t0 = time.monotonic()
        done = 0
        for x, y, ids, sgrnas in loader:
            all_x.append(x.clone())
            all_y.append(y.clone())
            all_ids.extend(ids)
            all_sgr.extend(sgrnas)
            done += len(y)
            elapsed = time.monotonic()-t0
            sps = done/elapsed if elapsed>0 else 0
            eta = (n-done)/sps if sps>0 else 0
            if done % (1024*20) < 1024 or done>=n:
                print(f"  {name}: {done}/{n} ({100*done/n:.1f}%) | {sps:.0f} samp/s | ETA {eta/60:.1f}min")

        # Pad to uniform max_len
        max_len = max(t.shape[1] for t in all_x)
        X = torch.cat([nn.functional.pad(t, (0,0,0,max_len-t.shape[1])) for t in all_x], dim=0)
        Y = torch.cat(all_y, dim=0)
        print(f"[precompute] {name}: {X.shape} {Y.shape}")
        torch.save({"features": X, "labels": Y, "ids": all_ids, "sgRNA_types": all_sgr}, out_dir / f"{name}.pt")
        del X, Y, all_x, all_y, all_ids, all_sgr

    print(f"[precompute] done → {out_dir}")

if __name__ == "__main__":
    main()
