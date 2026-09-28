# taj-judge

Two-tier Advantage-aware Judging (TAJ) for rubric-based RL: a feasibility study
following `judge_efficiency_experiment_plan.pdf` (target: MLSys 2027).

> **Status.** The Phase 1 replay pipeline is complete and tested. It has only
> been run on **simulated** logs, because the authoring environment had no GPU
> and no HuggingFace access. Simulated numbers exercise the code and show how
> the methods behave under stated assumptions. They are **not** evidence for
> or against Go/No-Go. The real decision needs the S0 run (Section 5.1).
>
> Internal only. Do not post code or results publicly before IP review (plan Section 10).

## Layout

| Path | What |
|---|---|
| `taj/rewards.py` | Rubric reward `r = Σ w·s / Z` and GRPO advantage (plan 2.3) |
| `taj/methods.py` | S0, S_cheap, S_rand, S_unc, S_bound, TAJ and ablations (plan 3.2, 3.5) |
| `taj/calibration.py` | Per-category isotonic calibration of Tier-1 P(yes) (plan 3.3) |
| `taj/cost.py` | Judge GPU-seconds model (prefill vs decode, prefix cache), fit from logs |
| `taj/replay.py` | Replay engine, metrics 1–8, Go/No-Go rules (plan 5.2, 5.3, 7) |
| `taj/simulate.py` | Synthetic S0 logs in the exact 5.1 schema (pipeline test only) |
| `taj/plots.py` | Key plot, ablations, waste, Tier-1 quality |
| `taj/judge/` | vLLM two-tier judge client and prompts (untested, needs GPU) |
| `taj/verl_reward.py` | verl batch reward fn for S0 that writes the Phase 1 parquet logs (untested) |
| `scripts/prepare_rar.py` | RaR-Science/Medicine → verl parquet (HF field names unverified) |
| `configs/s0_rar_science.sh` | S0 reproduction launch (plan 0.1 settings) |
| `scripts/run_phase1.py` | Phase 1 replay on real or simulated logs |
| `scripts/aggregate.py` | Mean ± std across seeds, Go/No-Go per scenario |

## Running

```bash
pip install numpy pandas pyarrow scipy scikit-learn matplotlib pytest
python -m pytest -q tests

# Real logs (after the S0 run):
python scripts/run_phase1.py --cells logs/cells.parquet --steps logs/steps.parquet \
    --fit-cost --out results/real_seed0

# Simulated logs:
python scripts/run_phase1.py --simulate --tier1-level medium --seed 0 --out results/sim_medium_seed0
python scripts/aggregate.py results/sim_*_seed* --out results/combined
```

## Design decisions made while implementing the plan

- **Equal budgets.** TAJ's 5% audit groups are paid out of the same Tier-2 budget B, so TAJ never gets more Tier-2 calls than S_unc or S_rand at the same β.
- **Fair calibration.** S_unc uses the same calibrated Tier-1 probabilities as TAJ, so the TAJ vs S_unc gap measures impact weighting and screening only, not calibration.
- **Warm-up is paid.** Calibrated methods run Tier 2 on every cell for the first 20 steps. Metrics are reported on post-warm-up steps. `judge_gpu_s_saved_300` amortises the warm-up over the plan's 300-step run.
- **Two cost scenarios.** *Conservative* (used for Go/No-Go): Tier 2 re-prefills every answer it touches. *Shared*: the answer prefix is still cached from Tier 1 (plan §3.1). To make sharing possible, the prompts put the criterion last.
- **Sign agreement** counts all answers. The sign of a zero advantage is 0, so wrongly declaring a group zero-variance counts as an error. `sign_agree_informative` restricts to answers where S0's advantage is non-zero.
- **Spearman** is computed within groups, over groups where S0's rewards are not constant. If a method is constant where S0 is not, it scores 0 for that group.
- **S_bound** certifies signs with the exact worst case for `r_i - mean(r)`. It reproduces the plan's §3.0 hand-check (8.75 points for G=8 and 10 unknown points) and is tested to never flip a sign.
- **GRPO std** uses ddof=1 to match verl.
