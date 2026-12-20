# Step 3c (Phase 2: adaptive top window on top of topfull_low0) — real run, 30 queries x 3 domains

Pulled directly from Kaggle via the API (`kaggle kernels output`), same situation as Phase 1.5: the
notebook's own git-push cell failed (no `GITHUB_TOKEN` secret on this API-pushed kernel), but the actual
experiment finished cleanly: `STATUS: ALL_DONE`.

`topadapt_top1_p2_d128`: lower windows always get zero reasoning (the confirmed `topfull_low0` gate --
`topfull_low256` was ruled out in Phase 1.5), and the *top* window uses the within-window ranking-agreement
stop rule (peek every 128 tokens, stop once the last 2 peeks agree on the top-1) instead of always spending
its full budget.

## `topadapt_top1_p2_d128` vs `full` (paired, ΔnDCG@10 with 95% CI)

| domain | ΔnDCG@10 [95% CI] | decode tokens saved | wall-clock vs full |
|---|---|---|---|
| biology | −0.0041 [−0.035, +0.022] | 77.0% | +30.5% faster |
| earth_science | −0.0259 [−0.062, +0.0075] | 78.8% | +29.4% faster |
| economics | −0.0239 [−0.066, +0.016] | 81.3% | +27.0% faster |

## Compared against `topfull_low0` (confirmed in Phase 1.5, `results/step3/20261218-0706-position30q/`)

| domain | token savings | wall-clock | accuracy CI |
|---|---|---|---|
| biology | 71.5% → 77.0% (+5.5pp) | **+41.3% → +30.5% (−10.8pp)** | [−0.041,+0.023] → [−0.035,+0.022] (~same) |
| earth_science | 74.1% → 78.8% (+4.7pp) | **+45.3% → +29.4% (−15.9pp)** | [−0.047,+0.020] → [−0.062,+0.0075] (worse, CI barely still includes 0) |
| economics | 75.5% → 81.3% (+5.8pp) | **+44.6% → +27.0% (−17.6pp)** | [−0.050,+0.032] → [−0.066,+0.016] (worse) |

## Reading — this does not improve on `topfull_low0`

The pattern is consistent across all three domains, not noisy: adding the within-window adaptive stop to
the top window buys a small additional token-count saving (~5 percentage points) at the cost of giving back
10–18 percentage points of the wall-clock win, and accuracy that is flat-to-worse (earth_science's CI now
barely includes 0, the closest any of this project's real runs has come to a real accuracy loss outside of
the already-ruled-out `topfull_low256`).

The mechanism is the same one that hurt `topfull_low256`: every extra `generate` call (here, the periodic
peeks inside the top window) re-pays a prefill, and on this hardware that cost is larger than the decode
tokens it saves. Limiting the extra calls to one window out of nine (rather than all of them, as in Steps 2–3)
reduced the damage but did not eliminate it.

**Conclusion: `topfull_low0` alone, with no within-window refinement, is the final confirmed method.** The
Phase 2 refinement this experiment tested does not earn its keep and should not be carried into Phase 3
(generalization) or the paper's main method -- it's worth reporting as a negative result / ablation (it
directly supports the "zero calls beats more calls, however cheap each call looks in tokens" reading that
also explains why `topfull_low256` failed), but not as a second competing method.

Files: `config.json`, `results.json`, `STATUS`, `<domain>/{bm25_top100.json,evaluation.json}`,
`<domain>/<policy>/{state.json,traces.jsonl.gz}`.
