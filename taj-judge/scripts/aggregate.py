#!/usr/bin/env python3
"""Aggregate Phase 1 runs across seeds (mean and std) and scenarios.

    python scripts/aggregate.py results/sim_*_seed* --out results/combined
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taj.replay import go_no_go  # noqa: E402

METRICS = ["tier2_frac", "sign_agree", "sign_agree_informative", "spearman", "adv_mae",
           "judge_gpu_s_saved", "judge_gpu_s_saved_shared", "judge_gpu_s_saved_300"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    curves, wastes, cats = [], [], []
    for r in map(Path, a.runs):
        m = re.match(r"(.+)_seed(\d+)$", r.name)
        scen, seed = m.group(1), int(m.group(2))
        c = pd.read_csv(r / "phase1_curve.csv").assign(scenario=scen, seed=seed)
        curves.append(c)
        s = json.load(open(r / "summary.json"))
        wastes.append(dict(scenario=scen, seed=seed, **s["waste"]))
        cats.append(pd.read_csv(r / "tier1_vs_tier2_by_category.csv").assign(scenario=scen, seed=seed))
    curve = pd.concat(curves)
    key = ["scenario", "method", "beta"]
    g = curve.groupby(key, dropna=False)[METRICS]
    agg = g.mean().join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds")).reset_index()
    agg.to_csv(out / "curve_mean.csv", index=False)

    waste = pd.DataFrame(wastes)
    wagg = waste.drop(columns="seed").groupby("scenario").mean().reset_index()
    wagg.to_csv(out / "waste_mean.csv", index=False)
    cat = pd.concat(cats).drop(columns="seed").groupby(["scenario", "category"]).mean().reset_index()
    cat.to_csv(out / "tier1_by_category_mean.csv", index=False)

    decisions = {}
    for scen, d in agg.groupby("scenario"):
        share = float(wagg.loc[wagg.scenario == scen, "judge_share_mean"].iloc[0])
        decisions[scen] = go_no_go(d, share)
        # also under the shared-prefix cost assumption
        d2 = d.assign(judge_gpu_s_saved=d.judge_gpu_s_saved_shared)
        decisions[scen]["verdict_if_prefix_shared"] = go_no_go(d2, share)["verdict"]
    json.dump(decisions, open(out / "go_no_go.json", "w"), indent=2, default=str)
    for s, d in decisions.items():
        print(s, d["verdict"], "| shared-prefix:", d["verdict_if_prefix_shared"])


if __name__ == "__main__":
    main()
