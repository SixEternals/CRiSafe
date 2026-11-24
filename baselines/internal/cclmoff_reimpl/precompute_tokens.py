"""
Precompute RNA-FM tokenization for the full CCLMoff dataset → .pt files.

Run once; training then loads tokens from the .pt files and skips the CPU
tokenization step.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader import (
    CCLMoffFrameDataset,
    load_cclmoff_dataframe,
    split_by_formal_json,
)
from my_model import ProtRNA
from utils.rnafm import tokenize_rnafm_sequences


def _pad_collate(alphabet: Any):
    """Collate that pads variable-length tokens to max in batch."""
    def collate_fn(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, list, list]:
        seqs = [item["seq"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        ids = [item["id"] for item in batch]
        sg_types = [item["sgRNA_type"] for item in batch]
        # Tokenize each sequence individually then pad to max in batch
        tokens_list = [tokenize_rnafm_sequences(alphabet, [s])[0] for s in seqs]
        tokens = torch.nn.utils.rnn.pad_sequence(
            [t.squeeze(0) for t in tokens_list], batch_first=True,
            padding_value=int(alphabet.padding_idx),
        )
        return tokens, labels, ids, sg_types
    return collate_fn


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute CCLMoff tokens for all splits.")
    p.add_argument("--data_path", required=True)
    p.add_argument("--formal_split_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=8)
    return p.parse_args()


def _tokenize_and_save(
    ds: CCLMoffFrameDataset,
    alphabet: Any,
    output_path: Path,
    batch_size: int,
    num_workers: int,
    split_name: str,
) -> None:
    """Tokenize an entire split, pad to uniform length, and save as a single .pt file."""
    collate_fn = _pad_collate(alphabet)

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers,
    )

    all_tokens: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_ids: list[str] = []
    all_sgrna: list[str] = []

    n_total = len(ds)
    t0 = time.monotonic()
    n_done = 0

    print(f"[precompute] {split_name}: {n_total} samples, batch_size={batch_size}")

    # First pass: collect all batches (already padded within batch)
    max_len = 0
    for tokens, labels, ids, sg_types in loader:
        all_tokens.append(tokens.clone())
        all_labels.append(labels.clone())
        all_ids.extend(ids)
        all_sgrna.extend(sg_types)
        max_len = max(max_len, tokens.shape[1])

        n_done += len(labels)
        elapsed = time.monotonic() - t0
        sps = n_done / elapsed if elapsed > 0 else 0
        eta = (n_total - n_done) / sps if sps > 0 else 0
        if n_done % (batch_size * 50) < batch_size or n_done >= n_total:
            print(f"  {split_name}: {n_done}/{n_total} ({100*n_done/n_total:.1f}%) "
                  f"| {sps:.0f} samp/s | ETA {eta/60:.1f}min")

    # Second pass: pad all to uniform max_len then concatenate
    print(f"[precompute] {split_name}: padding all to max_len={max_len}...")
    padded = []
    pad_val = int(alphabet.padding_idx)
    for t in all_tokens:
        if t.shape[1] < max_len:
            p = torch.full((t.shape[0], max_len - t.shape[1]), pad_val, dtype=t.dtype)
            t = torch.cat([t, p], dim=1)
        padded.append(t)

    tokens_cat = torch.cat(padded, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    print(f"[precompute] {split_name}: saving {tokens_cat.shape} tokens, "
          f"{len(all_ids)} ids → {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "tokens": tokens_cat,
        "labels": labels_cat,
        "ids": all_ids,
        "sgRNA_types": all_sgrna,
        "n_samples": len(all_ids),
    }, str(output_path))


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load RNA-FM alphabet (no GPU needed for tokenization)
    print("[precompute] loading RNA-FM backbone (CPU, for alphabet only)...")
    model = ProtRNA(freeze_rnafm=True)
    alphabet = model.get_alphabet()
    del model  # free memory

    # Load full CSV + split
    print(f"[precompute] loading CSV: {args.data_path}")
    t0 = time.monotonic()
    df = load_cclmoff_dataframe(args.data_path, max_rows=None)
    splits, meta = split_by_formal_json(
        df, args.formal_split_json, allow_debug_subset=False,
    )
    print(f"[precompute] splits: {meta['split_sizes']}")
    del df

    for split_name in ["train", "val", "test"]:
        ds = CCLMoffFrameDataset(splits[split_name])
        out_path = output_dir / f"{split_name}_tokens.pt"
        _tokenize_and_save(
            ds, alphabet, out_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            split_name=split_name,
        )
        del ds

    total_min = (time.monotonic() - t0) / 60
    print(f"\n[precompute] done in {total_min:.1f} min → {output_dir}")


if __name__ == "__main__":
    main()
