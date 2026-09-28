#!/usr/bin/env python3
"""Convert RaR-Science / RaR-Medicine (HF) to verl parquet with rubric in extra_info.

FIELD NAMES ARE UNVERIFIED (HuggingFace was not reachable when this was
written). Run with --inspect first and adjust QUESTION/REFERENCE/RUBRIC keys.

    python scripts/prepare_rar.py --dataset ScaleAI/RaR-Science --out data/rar_science
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

QUESTION, REFERENCE, RUBRIC = "question", "reference_answer", "rubric"
CATS = ("Essential", "Important", "Optional", "Pitfall")
RAR_W = {"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9}


def category(item):
    title = str(item.get("title", "")) + " " + str(item.get("description", ""))
    for c in CATS:
        if re.search(c, title, re.I):
            return c
    w = float(item.get("weight", 1))
    return "Pitfall" if w < 0 else "Essential" if w >= 5 else "Important" if w >= 3 else "Optional"


def convert(row, split, idx):
    rubric = [dict(text=str(it.get("description", it.get("title", ""))),
                   category=(c := category(it)), weight=RAR_W[c],
                   dataset_weight=float(it.get("weight", 1)))
              for it in row[RUBRIC]]
    return dict(data_source="rar", prompt=[{"role": "user", "content": row[QUESTION]}],
                ability="rubric", reward_model=dict(style="rubric", ground_truth=row[REFERENCE]),
                extra_info=dict(split=split, index=idx, question=row[QUESTION],
                                reference_answer=row[REFERENCE], rubric=rubric))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ScaleAI/RaR-Science")
    ap.add_argument("--out", default="data/rar_science")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    ds = load_dataset(a.dataset)
    if a.inspect:
        for split, d in ds.items():
            print(split, len(d), d.features)
            print(d[0])
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for split, d in ds.items():
        name = {"validation": "val"}.get(split, split)
        pd.DataFrame([convert(r, name, i) for i, r in enumerate(d)]).to_parquet(f"{a.out}/{name}.parquet")
        print(split, len(d))


if __name__ == "__main__":
    main()
