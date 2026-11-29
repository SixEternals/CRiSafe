"""
Protocol: [use_rnafm=false, split_mode=sgrna_safe, pos_weight<=50]
Data loading with formal_split_bl5_seed42.json.
"""
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

REQUIRED = ["sgRNA_seq", "off_seq", "label", "sgRNA_type", "id"]

class PairDataset(Dataset):
    """Stores strings; encoding done in collate_fn."""
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.reset_index(drop=True)
        self.s = self.df["sgRNA_seq"].astype(str).values
        self.o = self.df["off_seq"].astype(str).values
        self.l = self.df["label"].astype(np.int64).values
        self.i = self.df["id"].values
        self.t = self.df["sgRNA_type"].astype(str).values
    def __getitem__(self, idx):
        return (self.s[idx], self.o[idx], self.l[idx], self.i[idx], self.t[idx])
    def __len__(self): return len(self.df)
    def label_counts(self) -> dict[str,int]:
        c = self.df["label"].value_counts().to_dict()
        return {"observed_positive": int(c.get(1,0)), "unobserved_candidate": int(c.get(0,0))}

def load_and_split(csv_path: str|Path, json_path: str|Path,
                   max_rows: int|None=None, allow_debug: bool=False):
    df = pd.read_csv(csv_path, nrows=max_rows)
    for c in REQUIRED:
        if c not in df.columns: raise KeyError(f"Missing: {c}")
    with open(json_path) as f:
        formal = json.load(f)
    sm = formal.get("split_mode")
    if not sm or sm not in {"sgrna_safe","random","loo"}:
        raise KeyError(f"Bad split_mode: {sm!r}")
    js = formal["splits"]
    assigned = {n: set(js[n]["sgRNA_types"]) for n in ["train","val","test"]}
    for a,b in [("train","val"),("train","test"),("val","test")]:
        if assigned[a] & assigned[b]: raise ValueError(f"leak: {a}∩{b}")
    ds = {}
    lc = {}
    for n in ["train","val","test"]:
        sdf = df[df["sgRNA_type"].isin(assigned[n])].copy()
        ds[n] = PairDataset(sdf)
        c2 = sdf["label"].value_counts().to_dict()
        lc[n] = {"observed_positive": int(c2.get(1,0)), "unobserved_candidate": int(c2.get(0,0))}
    debug = max_rows is not None and len(df) < formal.get("data",{}).get("rows", float("inf"))
    if debug and not allow_debug: raise RuntimeError("Debug subset; use allow_debug=True")
    return ds, {"split_mode": sm, "split_sizes": {k:len(v) for k,v in ds.items()},
                "split_label_counts": lc, "debug_subset": debug}
