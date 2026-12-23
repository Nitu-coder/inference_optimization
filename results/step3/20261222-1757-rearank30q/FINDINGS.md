# Step 3e (Phase 3b, generalization axis 2: Rearank-7B) — topfull_low0 HOLDS across models

Pulled directly from Kaggle via the API (`kaggle kernels output`), same pattern as every prior real run:
no git-push cell in this notebook, so nothing to fail on -- `STATUS: ALL_DONE` cleanly. This is kernel
version 3; versions 1 and 2 failed on two separate bugs in the smoke-test harness itself (a GPU-memory
leak into the main run, then a missing `multiprocessing` `__main__` guard that crashed under tensor
parallelism) -- neither was a problem with Rearank-7B or the method. See the notebook-build commits for
the full diagnosis.

`le723z/Rearank-7B` (~8B, Qwen2.5-7B-based) instead of ReasonRank-7B, otherwise identical to Phase 1.5:
same BRIGHT domains, same window/stride, same `topfull_low0` policy, unchanged. A smoke test (policy
`full` on 3 queries) confirmed 27/27 windows (100%) produced a parseable `<think>/<answer>` span before
this run was allowed to start -- Rearank-7B follows the same convention ReasonRank-7B does.

## `topfull_low0` vs `full` (paired, ΔnDCG@10 with 95% CI)

| domain | ΔnDCG@10 [95% CI] | decode tokens saved | wall-clock vs full |
|---|---|---|---|
| biology | −0.0049 [−0.036, +0.023] | 78.1% | **+63.4% faster** |
| earth_science | −0.0190 [−0.088, +0.057] | 77.0% | **+50.4% faster** |
| economics | −0.0065 [−0.027, +0.009] | 77.5% | **+47.0% faster** |

## Compared against ReasonRank-7B (Phase 1.5, confirmed method)

| domain | ReasonRank wall-clock | Rearank wall-clock |
|---|---|---|
| biology | +41.3% | **+63.4%** |
| earth_science | +45.3% | +50.4% |
| economics | +44.6% | +47.0% |

Every pre-registered bar clears on all 3 domains, same as ReasonRank-7B: accuracy CIs include 0, token
savings comfortably above 60% (77–78%, a bit higher than ReasonRank's 71–75%), and wall-clock is not just
positive but **stronger** on Rearank-7B across the board. Earth_science's CI is noticeably wider than the
other two ([−0.088, +0.057] vs. roughly ±0.03 elsewhere) -- still safely includes 0, but worth noting
given n=30/domain.

## Reading

**`topfull_low0` is not ReasonRank-specific.** Combined with Phase 3a (TREC DL, same ReasonRank-7B model,
large significant accuracy loss on both years), the generalization picture is now:

- **Holds across models, same benchmark** (BRIGHT: ReasonRank-7B and Rearank-7B both confirmed) --
  this was Phase 3b's question, and the answer is yes.
- **Does not hold across benchmarks, same model** (ReasonRank-7B: BRIGHT confirmed, TREC DL fails) --
  this was Phase 3a's question, and the answer is no, unconditionally.

Together these say the boundary condition identified in Phase 3a (the method works when the first-stage
ranking is already close to right, so reasoning mainly polishes the top window) is a property of the
*benchmark's* retrieval difficulty, not of any one model's training. That is a stronger, cleaner claim for
the paper than either phase alone would support: the mechanism generalizes across models exactly as a
real effect should, and fails in exactly the regime the mechanism's own logic predicts it should fail in.

Files: `config.json`, `results.json`, `STATUS`, `<domain>/{bm25_top100.json,evaluation.json}`,
`<domain>/<policy>/{state.json,traces.jsonl.gz}`.
