# Phase 1 results: simulated replay (pipeline validation)

> **These are not experimental results.** No GPU run of S0 has happened yet. Every number
> below comes from `taj/simulate.py`, whose assumptions (Tier-1 quality, how thinking length
> depends on difficulty, step-time split) set the outcome. Use this report to check that the
> pipeline works, to see which quantities decide Go/No-Go, and to see what to measure first
> once real logs exist.

**Setup.** 120 steps × 96 prompts × 16 answers × 5–12 criteria (mean 8.5), about 1.57M cells per run.
RaR categorical weights. Warm-up of 20 steps, then calibration is refit every 20 steps. Seeds 0 and 1;
seed-to-seed std is ≤ 0.4 points everywhere. There are three Tier-1 quality scenarios; cell-level
agreement between Tier 1 and Tier 2 is 80% (weak), 88% (medium) and 91% (strong).
Savings use the conservative cost model unless marked *shared*.

## Go / No-Go (plan Section 7): NO-GO in all three simulated scenarios

| Criterion | weak | medium | strong |
|---|---|---|---|
| Judge ≥ 25% of step time | 49% ✅ (assumed) | 49% ✅ (assumed) | 49% ✅ (assumed) |
| S_cheap sign agreement < 93% | 75.2% ✅ | 82.5% ✅ | 84.4% ✅ |
| TAJ at β ≤ 0.3: sign ≥ 97%, ρ ≥ 0.93, saved ≥ 50% | ❌ 89.5% / 0.864 / 46% | ❌ 95.7% / 0.956 / 42% | ❌ 97.8% / 0.979 / **39%** |
| TAJ beats S_unc by ≥ 2 pts (at β = 0.3) | ✅ +3.5 | ❌ +0.8 | ❌ +0.0 |

The sharp criterion is **savings**. Even in the strong scenario, where TAJ meets both accuracy
targets at β = 0.3, it saves only 39% of judge GPU-seconds (47% with the shared prefix). That is
below the 50% bar.

## Finding 1: β = 0.3 does not mean 70% saved

At β = 0.3, TAJ's cost relative to S0 splits into:

| Component | Share of S0 cost |
|---|---|
| Tier 1 on every cell (answer-prefix prefill dominates) | 14.3% |
| Tier 2 on 30% of cells | 40–47% (each routed cell costs 1.3–1.6× an average cell) |

Two effects cause this. Cells near the decision boundary are the ones routed, and they are the
ones a thinking judge thinks longest about (a simulator assumption). A routed answer also has to
re-prefill its prefix. **With these numbers the plan's thresholds cannot all be met at once:**
`saved ≥ 50%` at `β = 0.3` needs `Tier-1 share + 0.3 × (routed-cell cost ratio) ≤ 0.5`,
meaning a routed-cell cost ratio ≤ 1.19.

**Measure first on real logs:** (a) Tier-1 cost as a share of S0, and (b) the correlation
between `tier2_decode_tokens` and Tier-1 uncertainty. Both can be read from the first few
S0 steps.

## Finding 2: the value of `impact` shrinks as Tier 1 improves (risk R2)

Sign-agreement gain of TAJ over S_unc (same calibration, same budget):

| β | weak | medium | strong |
|---|---|---|---|
| 0.1 | +2.3 | +1.3 | +0.7 |
| 0.2 | +3.5 | +1.5 | +0.6 |
| 0.3 | +3.5 | +0.8 | +0.0 |

Removing `impact` from TAJ costs 0.1–4.2 points (see the `TAJ-no-impact` rows). The loss is largest for a weak Tier 1 and small β. With a good
cheap judge, uncertainty alone already finds most of the verdicts that flip signs. Impact
weighting helps most when the budget is tight or Tier 1 is weak.

## Finding 3: the 5% audit is expensive at small β

Audit groups come out of the same budget. At β = 0.1 that is half the Tier-2 budget.
`TAJ-no-audit` beats TAJ by 1.6–1.8 points at β = 0.1. **Recommendation:** pay for the audit
outside the budget, or audit about 1% of groups.

## Other checks

- **S_bound** (version 1): 100% sign agreement, but it judges 98% of cells and costs **12% more
  than S0**. This confirms the plan's §3.0 hand-check.
- **Group screening** adds nothing here: only 2.1% of groups are zero-variance in the simulation.
  Real RaR data may have more easy or impossible prompts; metric 1 on real logs decides this.
- **W2**: 26% of (group, criterion) columns are non-discriminating (all pass or all fail).
- **Calibration** changes sign agreement by −0.3 to +1.0 points. The 20-step full-Tier-2 warm-up
  costs 2–7 points of savings when amortised over 300 steps (`judge_gpu_s_saved_300`), so here it
  does not pay for itself. Isotonic calibration per category cannot reorder cells within a
  category. A cheaper warm-up (a sample of cells, not all of them) is worth trying.
- **Judge cost split**: 13% prefill, 87% decode (thinking tokens dominate).

## Phase 1 table (metrics 5–8, mean of 2 seeds, medium scenario)

| Method | β | Sign agree | Spearman | Adv. MAE | Saved | Saved (shared) |
|---|---|---|---|---|---|---|
| S_cheap | – | 82.5% | 0.754 | 0.412 | 85.7% | 85.7% |
| S_bound | – | 100.0% | 0.996 | 0.009 | −12.2% | −2.9% |
| S_rand | 0.1 / 0.2 / 0.3 / 0.5 | 83.7 / 84.8 / 86.2 / 89.0% | 0.778 / 0.801 / 0.823 / 0.870 | 0.387 / 0.361 / 0.333 / 0.269 | 71 / 60 / 50 / 31% | 77 / 68 / 58 / 40% |
| S_unc | 0.1 / 0.2 / 0.3 / 0.5 | 87.6 / 91.6 / 94.9 / 98.8% | 0.841 / 0.902 / 0.946 / 0.989 | 0.300 / 0.209 / 0.131 / 0.030 | 67 / 52 / 39 / 18% | 72 / 59 / 47 / 27% |
| **TAJ** | 0.1 / 0.2 / 0.3 / 0.5 | **89.0 / 93.1 / 95.7 / 98.8%** | **0.856 / 0.920 / 0.956 / 0.990** | **0.280 / 0.181 / 0.115 / 0.031** | 72 / 55 / 42 / 19% | 75 / 62 / 50 / 28% |

The full tables for every scenario, ablation and β are in `results/combined/curve_mean.csv`. Per-run plots are in `results/sim_*_seed*/`.

## Next steps

1. Get data/legal approval for RaR and RubricHub, and open HuggingFace access. Run `scripts/prepare_rar.py --inspect` to confirm the field names.
2. Run S0 for 150 steps (`configs/s0_rar_science.sh`) with the vLLM judge. It needs 8 GPUs.
3. Run `scripts/run_phase1.py --cells ... --steps ... --fit-cost` on the real logs. Check Finding 1 first.
4. If Finding 1 holds on real data, the cheapest fixes to try are: A1 (rule checks, which remove Tier-1 cost for exact-match criteria), B3 (a shorter thinking budget on routed cells), and sharing the Tier-1 prefix cache (D4).
