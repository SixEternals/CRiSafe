"""
Precompute Nucleotide Transformer frozen embeddings for all splits → float16 .pt.
"""
import sys, time, argparse
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path: sys.path.insert(0, str(_REPO))
import torch
from torch.utils.data import DataLoader
from dataset import load_and_split, PairDataset
from tokenizer_utils import get_tokenizer, get_model, embed_pair


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--output_dir", default="results/external_baselines/nucleotide_transformer_frozen_current_formal_v1/cache")
    args = p.parse_args()

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = args.device

    print("[precompute] loading tokenizer...")
    tok = get_tokenizer()
    print("[precompute] loading NT backbone...")
    model = get_model(device)
    print(f"[precompute] loading data...")
    ds, meta = load_and_split("data/cclmoff/09212024_CCLMoff_dataset.csv",
                               "formal_split_bl5_seed42.json")
    print(f"[precompute] splits: {meta['split_sizes']}")

    for name in ["train","val","test"]:
        d = ds[name]
        n = len(d)
        all_emb = torch.zeros((n, 1280), dtype=torch.float16)
        all_labels = torch.zeros(n, dtype=torch.float32)
        all_ids = []
        all_sgr = []
        t0 = time.monotonic(); done = 0

        # Batch: tokenize batch, forward, collect
        for i in range(0, n, args.batch_size):
            batch_end = min(i+args.batch_size, n)
            # Collect batch strings
            sgs, offs, labs, ids_, sgs_ = [], [], [], [], []
            for j in range(i, batch_end):
                sg, off, lab, sid, st = d[j]
                sgs.append(sg); offs.append(off); labs.append(float(lab))
                ids_.append(str(sid) if sid is not None and str(sid)!="nan" else f"row_{j}")
                sgs_.append(str(st))

            # Batch-tokenize all pairs
            norm_pairs = []
            for sg, off in zip(sgs, offs):
                from tokenizer_utils import normalize_seq
                sn, _ = normalize_seq(sg); on, _ = normalize_seq(off)
                norm_pairs.append(sn+on)
            tokens = tok(norm_pairs, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)

            with torch.no_grad():
                ret = model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
            embs = ret.last_hidden_state.mean(dim=1).cpu().half()  # (B, 1280)

            bsz = batch_end - i
            all_emb[i:batch_end] = embs[:bsz]
            for j in range(bsz):
                all_labels[i+j] = labs[j]
            all_ids.extend(ids_); all_sgr.extend(sgs_)
            done += bsz

            elapsed = time.monotonic()-t0
            sps = done/elapsed if elapsed>0 else 0
            eta = (n-done)/sps if sps>0 else 0
            if i % (args.batch_size*10) == 0:
                print(f"  {name}: {done}/{n} ({100*done/n:.1f}%) | {sps:.0f} samp/s | ETA {eta/60:.1f}min")

        torch.save({"features": all_emb, "labels": all_labels,
                     "ids": all_ids, "sgRNA_types": all_sgr}, out/f"{name}.pt")
        print(f"[precompute] {name}: {all_emb.shape} -> {out/name}.pt")
    print(f"[precompute] done in {(time.monotonic()-t0)/60:.1f}min")

if __name__=="__main__":
    main()
