#!/usr/bin/env python3
"""Phase 1 offline replay: metrics 1-8, key plot, Go/No-Go (plan Sections 5, 7, 9).

Real logs:
    python scripts/run_phase1.py --cells logs/cells.parquet --steps logs/steps.parquet --out results/real_seed0
Simulated logs (pipeline test only):
    python scripts/run_phase1.py --simulate --tier1-level medium --seed 0 --out results/sim_medium_seed0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taj.cost import CostModel  # noqa: E402
from taj.replay import go_no_go, replay, summarize, waste_metrics  # noqa: E402
from taj.simulate import SimConfig, simulate  # noqa: E402
from taj import plots  # noqa: E402

TABLE_BETAS = [0.1, 0.2, 0.3, 0.5]
CURVE_BETAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]
METHODS = ["S0", "S_cheap", "S_rand", "S_unc", "S_bound", "TAJ",
           "TAJ-no-impact", "TAJ-no-screen", "TAJ-no-audit", "TAJ-no-cal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells"); ap.add_argument("--steps")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--tier1-level", default="medium")
    ap.add_argument("--sim-steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--refit-every", type=int, default=20)
    ap.add_argument("--fit-cost", action="store_true", help="fit GPU-s/token from step log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.simulate:
        cfg = SimConfig(n_steps=args.sim_steps, tier1_level=args.tier1_level, seed=args.seed)
        cells, steps = simulate(cfg)
        meta = {"data": "SIMULATED", "sim_config": {k: v for k, v in cfg.__dict__.items()}}
        cells.to_parquet(out / "cells.parquet", index=False)
        steps.to_parquet(out / "steps.parquet", index=False)
    else:
        cells, steps = pd.read_parquet(args.cells), pd.read_parquet(args.steps)
        meta = {"data": "REAL", "cells": args.cells, "steps": args.steps}
    cost = CostModel.fit_from_logs(cells, steps) if args.fit_cost else CostModel()
    meta.update(seed=args.seed, warmup=args.warmup, refit_every=args.refit_every,
                cost_model=cost.__dict__, n_cells=len(cells), n_steps=int(cells.step.nunique()))
    print(f"[{time.time()-t0:.0f}s] {len(cells):,} cells, {meta['n_steps']} steps", flush=True)

    waste, waste_steps, cat = waste_metrics(cells, steps, cost)
    waste_steps.to_csv(out / "waste_per_step.csv", index=False)
    cat.to_csv(out / "tier1_vs_tier2_by_category.csv", index=False)
    print(f"[{time.time()-t0:.0f}s] waste metrics done", flush=True)

    per_step = replay(cells, cost, METHODS, sorted(set(TABLE_BETAS + CURVE_BETAS)),
                      warmup=args.warmup, refit_every=args.refit_every, seed=args.seed)
    per_step.to_csv(out / "replay_per_step.csv", index=False)
    table = summarize(per_step, warmup=args.warmup)
    table.to_csv(out / "phase1_curve.csv", index=False)
    t = table[table.beta.isna() | table.beta.round(3).isin(TABLE_BETAS)]
    t.to_csv(out / "phase1_table.csv", index=False)

    decision = go_no_go(table, waste["judge_share_mean"])
    if meta["data"] == "SIMULATED":
        decision["note"] = ("SIMULATED DATA: this verdict only exercises the Go/No-Go code. "
                            "Criteria 1-2 are fixed by simulator assumptions.")
    json.dump(dict(meta=meta, waste=waste, go_no_go=decision),
              open(out / "summary.json", "w"), indent=2, default=str)
    plots.make_all(out, table, waste_steps, cat, per_step, title_suffix=" [SIMULATED]" if args.simulate else "")
    print(f"[{time.time()-t0:.0f}s] done -> {out}  verdict={decision['verdict']}", flush=True)


if __name__ == "__main__":
    main()
