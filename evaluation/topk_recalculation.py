#!/usr/bin/env python3
"""Macro and micro Recall@K from a per-site prediction table.

Input CSV needs: a guide column (default `sgRNA_type`), `label`, `probability`.
All candidate rows must be present; the script does not sample.

Usage:
    python evaluation/topk_recalculation.py \
        --predictions runs/crisafe/test_predictions.csv \
        --guide-col sgRNA_type --score-col probability \
        --ks 1,5,10,20,50,100,200,500
"""
import argparse
import numpy as np
import pandas as pd


def recall_at_k(df, guide_col, score_col, ks):
    rows = []
    for k in ks:
        macro, hits, total_pos, n_guides = [], 0, 0, 0
        for _, g in df.groupby(guide_col, sort=False):
            npos = int(g["label"].sum())
            if npos == 0:
                continue
            top = g.sort_values(score_col, ascending=False).head(k)
            h = int(top["label"].sum())
            macro.append(h / npos)
            hits += h
            total_pos += npos
            n_guides += 1
        rows.append(dict(k=k, macro_recall=float(np.mean(macro)),
                         micro_recall=hits / total_pos, hits=hits,
                         positives=total_pos, guides=n_guides))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--guide-col", default="sgRNA_type")
    ap.add_argument("--score-col", default="probability")
    ap.add_argument("--ks", default="1,5,10,20,50,100,200,500")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.predictions)
    ks = [int(x) for x in a.ks.split(",")]
    out = recall_at_k(df, a.guide_col, a.score_col, ks)
    p = a.out or a.predictions.replace(".csv", "_topk.csv")
    out.to_csv(p, index=False)
    print(out.to_string(index=False))
    print("written", p)


if __name__ == "__main__":
    main()
