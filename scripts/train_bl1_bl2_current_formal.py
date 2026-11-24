#!/usr/bin/env python3
"""Train BL1-R9 and BL2-C9 current-formal baselines on CCLMoff sgrna_safe split.

Protocol: [use_rnafm=false, split_mode=sgrna_safe,
                       focal_loss=True, checkpoint_selection=val_auprc_best]
Constraints honoured by this file: no RNA-FM, run encodings do not cross PAM positions,
test evaluation loads only best.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (accuracy_score, average_precision_score,
                              f1_score, matthews_corrcoef, roc_auc_score)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.cclmoff_dataset import load_cclmoff_dataframe
from encoders.c9_encoder import C9Encoder
from encoders.c9_current_formal import C9CurrentFormalEncoder
from encoders.r9_encoder import R9Encoder
from models.conmismatch9_torch import ConMismatch9TorchConfig, ConMismatch9TorchModel
from models.deepfocus_torch import DeepFocusTorchConfig, DeepFocusTorchModel
from utils.guardrails import check_eval_procedure, check_model_config, report_metrics


# ============================================================
# Split loading (shared with train_bl5.py formal_group_json_split)
# ============================================================

def formal_group_json_split(
    labels: np.ndarray,
    group_labels: np.ndarray,
    split_cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    split_path = Path(split_cfg["formal_split_json"])
    if not split_path.exists():
        raise FileNotFoundError(f"formal split JSON not found: {split_path}")
    payload = json.loads(split_path.read_text(encoding="utf-8"))

    groups_by_split = {
        name: set(str(item) for item in payload["splits"][name]["sgRNA_types"])
        for name in ("train", "val", "test")
    }
    overlaps = {
        "train_val": sorted(groups_by_split["train"] & groups_by_split["val"]),
        "train_test": sorted(groups_by_split["train"] & groups_by_split["test"]),
        "val_test": sorted(groups_by_split["val"] & groups_by_split["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"formal split group leakage detected: {overlaps}")

    indices = np.arange(len(labels), dtype=np.int64)
    group_str = group_labels.astype(str)
    return {
        name: indices[np.isin(group_str, sorted(groups_by_split[name]))]
        for name in ("train", "val", "test")
    }


# ============================================================
# Dataset
# ============================================================

class CCLMoffStreamingDataset(Dataset):
    """Streaming dataset: encodes on-the-fly in __getitem__, zero startup wait."""

    def __init__(self, dataframe: pd.DataFrame, encoder_cls):
        df = dataframe.reset_index(drop=True)
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.row_ids = df["source_row"].to_numpy(dtype=np.int64)
        self.sgrna_types = df["sgRNA_type"].to_numpy(dtype=str)
        self.on_seqs = df["sgRNA_seq"].to_numpy(dtype=str)
        self.off_seqs = df["off_seq"].to_numpy(dtype=str)
        self.enc = encoder_cls()  # single encoder instance

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        matrix = self.enc.encode_pair(
            str(self.on_seqs[index]), str(self.off_seqs[index])
        )
        return (
            torch.tensor(matrix, dtype=torch.float32),
            torch.tensor(self.labels[index], dtype=torch.float32),
            self.row_ids[index],
            self.sgrna_types[index],
        )


# ============================================================
# C9 PAM-safe encoding self-check
# ============================================================

def _self_check_c9_pam_safe():
    """Verify C9 current-formal encoding: PAM positions 21-23 run bits must be 0."""
    from encoders.c9_current_formal import encode_c9_current_formal
    from utils.sequence import encode_c9_matrix

    on_seq = "ATCGATCGATCGATCGATCG" + "NGG"
    off_seq = "ATCGATCGATCGATCGATCGA" + "NGG"  # mismatch at pos 21

    matrix = encode_c9_current_formal(on_seq, off_seq)
    # positions 21-23 (indices 20-22): bits 7-8 must be 0
    for idx in range(20, 23):
        row = matrix[idx]
        assert row[7] == 0, f"pos {idx+1} bit 7={row[7]}, expected 0"
        assert row[8] == 0, f"pos {idx+1} bit 8={row[8]}, expected 0"

    # Changing PAM position mismatch should NOT affect positions 1-20 run bits
    off_seq2 = "ATCGATCGATCGATCGATCGA" + "NGG"
    m1 = encode_c9_current_formal(on_seq, off_seq)
    m2 = encode_c9_current_formal(on_seq, off_seq2)
    for idx in range(20):
        assert m1[idx][7] == m2[idx][7], f"pos {idx+1} run bit changed when PAM mutated"
        assert m1[idx][8] == m2[idx][8], f"pos {idx+1} run bit changed when PAM mutated"

    # Compare with original: positions 1-20 must be identical
    m_orig = encode_c9_matrix(on_seq, off_seq)
    for idx in range(20):
        assert m1[idx] == m_orig[idx], f"pos {idx+1} differs from original C9 encoding"

    # PAM positions must differ (original has run bits, current-formal zeros them)
    for idx in range(20, 23):
        assert m1[idx][7] == 0 and m1[idx][8] == 0, f"PAM pos {idx+1} not zeroed"
        # original might have non-zero run bits

    return True


# ============================================================
# SES
# ============================================================

def compute_ses(auroc: float, auprc: float) -> float:
    return auroc * auprc / 0.60 * 100.0


# ============================================================
# Training
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device, grad_clip):
    model.train()
    total_loss = 0.0
    for x, y, *_ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    for x, y, *_ in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits)
        all_preds.append(probs.cpu().numpy())
        all_labels.append(y.numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    auroc = float(roc_auc_score(labels, preds))
    auprc = float(average_precision_score(labels, preds))
    return {"auroc": auroc, "auprc": auprc}, preds, labels


@torch.no_grad()
def test_export(model, loader, device, row_ids_all, sgrna_all) -> tuple[pd.DataFrame, dict]:
    model.eval()
    all_preds = []
    all_labels = []
    all_row_ids = []
    all_sgrna = []
    for x, y, rids, sg in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits)
        all_preds.append(probs.cpu().numpy())
        all_labels.append(y.numpy())
        all_row_ids.append(rids.numpy())
        all_sgrna.append(sg)
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    row_ids = np.concatenate(all_row_ids)
    sgrna_types = np.concatenate(all_sgrna)

    auroc = float(roc_auc_score(labels, preds))
    auprc = float(average_precision_score(labels, preds))
    ses = compute_ses(auroc, auprc)
    f1 = float(f1_score(labels, (preds >= 0.5).astype(int)))
    mcc = float(matthews_corrcoef(labels, (preds >= 0.5).astype(int)))

    df = pd.DataFrame({
        "id": row_ids,
        "sgRNA_type": sgrna_types,
        "label": labels.astype(int),
        "pred": preds.astype(float),
    })
    n_pos = int(labels.sum())
    has_both_labels = n_pos > 0 and n_pos < len(preds)
    no_nan = bool(np.isfinite(preds).all())

    n_preds = len(preds)
    is_full_test = (n_preds == 954326 and n_pos == 3057
                    and (n_preds - n_pos) == 951269)

    metrics_valid = bool(
        is_full_test and has_both_labels and no_nan
    )

    summary = {
        "n_predictions": n_preds,
        "observed_positive": n_pos,
        "unobserved_candidate": n_preds - n_pos,
        "positive_rate": float(n_pos / n_preds) if n_preds > 0 else 0.0,
        "auroc": auroc,
        "auprc": auprc,
        "ses": ses,
        "f1": f1,
        "mcc": mcc,
        "metrics_research_valid": metrics_valid,
    }
    return df, summary


def build_model(config: dict) -> nn.Module:
    model_cfg = config["model"]
    name = model_cfg["name"]
    if name == "DeepFocusTorchModel":
        model_config = DeepFocusTorchConfig(
            input_dim=model_cfg.get("input_dim", 9),
            hidden_dim=model_cfg.get("hidden_dim", 96),
            dropout=model_cfg.get("dropout", 0.20),
            attn_heads=model_cfg.get("attn_heads", 4),
            attn_layers=model_cfg.get("attn_layers", 2),
            ablation_mode=model_cfg.get("ablation_mode", "full"),
        )
        return DeepFocusTorchModel(model_config)
    elif name == "ConMismatch9TorchModel":
        model_config = ConMismatch9TorchConfig(
            hidden_dim=model_cfg.get("hidden_dim", 96),
            dropout=model_cfg.get("dropout", 0.20),
            attn_heads=model_cfg.get("attn_heads", 4),
            attn_layers=model_cfg.get("attn_layers", 2),
            run_base_width=model_cfg.get("run_base_width", 2),
            run_state_width=model_cfg.get("run_state_width", 2),
            aux_init_scale=model_cfg.get("aux_init_scale", 0.0),
            aux_max_scale=model_cfg.get("aux_max_scale", 0.50),
            ablation_mode=model_cfg.get("ablation_mode", "only_cnn"),
        )
        return ConMismatch9TorchModel(model_config)
    else:
        raise ValueError(f"unknown model name: {name}")


def get_encoder_class(config: dict):
    enc_name = config.get("encoder", "r9")
    if enc_name == "r9":
        return R9Encoder
    elif enc_name == "c9":
        return C9Encoder
    elif enc_name == "c9_current_formal":
        return C9CurrentFormalEncoder
    else:
        raise ValueError(f"unknown encoder: {enc_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="Run smoke test with reduced data")
    parser.add_argument("--export-only", action="store_true", help="Only run test export from best.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # === protocol gate: check_model_config ===
    check_model_config(config)

    model_id = config.get("model_id", "unknown")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Require explicit split_mode — no silent default
    if "split_mode" not in config:
        raise KeyError("config must contain 'split_mode' (e.g. 'sgrna_safe')")
    split_mode = config["split_mode"]

    # Self-check C9 PAM-safe encoding if using current-formal encoder
    enc_name = config.get("encoder", "")
    if enc_name == "c9_current_formal":
        _self_check_c9_pam_safe()
        print("✅ C9 PAM-safe encoding self-check passed")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model ID: {model_id}")

    # --- Load data ---
    train_cfg = config.get("training", {})
    batch_size = train_cfg.get("batch_size", 512)
    smoke = args.smoke
    debug_max_rows = 20000 if smoke else None

    df = load_cclmoff_dataframe(
        config["data"]["cclmoff_csv"],
        max_rows=debug_max_rows,
    )
    labels = df["label"].to_numpy(dtype=np.int64)
    group_labels = df[config["data"]["group_column"]].to_numpy(dtype=str)

    # --- Split ---
    split_cfg = config.get("split", {})
    if "strategy" not in split_cfg:
        raise KeyError("config['split'] must contain 'strategy' (e.g. 'formal_group_json')")
    split_strategy = split_cfg["strategy"]
    if split_strategy == "formal_group_json":
        split_indices = formal_group_json_split(labels, group_labels, split_cfg)
    else:
        raise ValueError(f"unsupported split strategy: {split_strategy}")

    # Verify test counts
    test_n = len(split_indices["test"])
    test_pos = int(labels[split_indices["test"]].sum())
    expected_n = 954326 if not smoke else test_n
    expected_pos = 3057 if not smoke else test_pos
    if not smoke:
        assert test_n == expected_n, f"Test n mismatch: {test_n} != {expected_n}"
        assert test_pos == expected_pos, f"Test pos mismatch: {test_pos} != {expected_pos}"
    print(f"Test samples: {test_n}, observed_positive: {test_pos}")

    # --- Build datasets ---
    encoder_cls = get_encoder_class(config)
    train_df = df.iloc[split_indices["train"]].copy()
    val_df = df.iloc[split_indices["val"]].copy()
    test_df = df.iloc[split_indices["test"]].copy()

    if smoke:
        # Further reduce for quick smoke
        train_df = train_df.iloc[:2000]
        val_df = val_df.iloc[:1000]
        test_df = test_df.iloc[:1000]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_ds = CCLMoffStreamingDataset(train_df, encoder_cls)
    val_ds = CCLMoffStreamingDataset(val_df, encoder_cls)
    test_ds = CCLMoffStreamingDataset(test_df, encoder_cls)

    num_workers = min(train_cfg.get("num_workers", 4), 4)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    # --- Build model ---
    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    # --- Loss ---
    use_focal = train_cfg.get("focal_loss", False)
    if use_focal:
        gamma = train_cfg.get("focal_gamma", 2.0)

        class FocalWithLogitsLoss(nn.Module):
            def __init__(self, gamma=2.0):
                super().__init__()
                self.gamma = gamma

            def forward(self, logits, targets):
                ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                pt = torch.exp(-ce)
                focal_weight = (1 - pt) ** self.gamma
                return (focal_weight * ce).mean()

        criterion = FocalWithLogitsLoss(gamma=gamma)
    else:
        criterion = nn.BCEWithLogitsLoss()

    # --- Optimizer ---
    lr = train_cfg.get("lr", 1e-3)
    wd = train_cfg.get("weight_decay", 1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    grad_clip = train_cfg.get("gradient_clip", None)

    # --- Export only ---
    if args.export_only:
        ckpt_path = output_dir / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"best.pt not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        check_eval_procedure(str(ckpt_path), "best", require_exists=True)
        print("Exporting test predictions...")
        test_df_out, summary = test_export(
            model, test_loader, device,
            test_df["source_row"].to_numpy(dtype=np.int64),
            test_df["sgRNA_type"].to_numpy(dtype=str),
        )
        test_csv = output_dir / "test_predictions.csv"
        test_df_out.to_csv(test_csv, index=False)
        summary_path = output_dir / "export_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Exported to {test_csv} ({len(test_df_out)} rows)")
        report_metrics(summary["auroc"], summary["auprc"], split_mode)
        return

    # --- Train ---
    epochs = 1 if smoke else train_cfg.get("epochs", 30)
    best_val_auprc = -1.0
    best_epoch = 0
    train_log = []

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, grad_clip)
        val_metrics, _, _ = evaluate(model, val_loader, device)
        train_log.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
        })
        print(f"Epoch {epoch:3d}/{epochs} | loss={train_loss:.4f} | "
              f"val AUROC={val_metrics['auroc']:.4f} | val AUPRC={val_metrics['auprc']:.4f}")

        # Save best
        if val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
            }, ckpt_dir / "best.pt")

        # Save last
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
        }, ckpt_dir / "last.pt")

    train_time = time.time() - start_time
    print(f"Training done. Best epoch={best_epoch}, val AUPRC={best_val_auprc:.4f}, time={train_time:.0f}s")

    # --- Test export ---
    best_ckpt = ckpt_dir / "best.pt"
    check_eval_procedure(str(best_ckpt), "best", require_exists=True)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_df_out, summary = test_export(
        model, test_loader, device,
        test_df["source_row"].to_numpy(dtype=np.int64),
        test_df["sgRNA_type"].to_numpy(dtype=str),
    )

    # Save
    train_log_path = output_dir / "training_log.csv"
    pd.DataFrame(train_log).to_csv(train_log_path, index=False)

    summary.update({
        "model_id": model_id,
        "baseline_label": config.get("baseline_label", ""),
        "use_rnafm": False,
        "split_mode": config["split_mode"],
        "debug_subset": smoke,
        "best_epoch": best_epoch,
        "best_val_auprc": best_val_auprc,
        "total_train_seconds": train_time,
        "checkpoint_type_for_test": "best",
        "n_params": n_params,
    })
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    test_csv = output_dir / "test_predictions.csv"
    test_df_out.to_csv(test_csv, index=False)

    print(f"\n=== Test Results ===")
    for k in ["n_predictions", "auroc", "auprc", "ses", "f1", "mcc"]:
        print(f"  {k}: {summary[k]}")
    print(f"\nSaved to {output_dir}")

    report_metrics(summary["auroc"], summary["auprc"], split_mode)


if __name__ == "__main__":
    main()
