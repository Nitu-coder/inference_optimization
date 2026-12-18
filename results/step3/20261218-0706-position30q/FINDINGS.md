# Step 3b (position budget), real run: biology + earth_science + economics complete, 30 queries each

Pulled directly from Kaggle via the API (`kaggle kernels output`), not via the notebook's own git-push cell
(that cell failed: no `GITHUB_TOKEN` Kaggle secret was attached to this kernel, since it was pushed
programmatically rather than through the web UI). The actual experiment is unaffected: `STATUS: ALL_DONE`,
~2.96 GPU-hours on T4 x2, no partial domains.

ReasonRank-7B, BM25 top-100, window 20 / step 10 (9 windows; only the last, [0,20), writes the final top-10).
Policies: `full`, `topfull_low0` (lower windows get zero reasoning), `topfull_low256` (lower windows capped at
256 tokens). Prefix caching off, max_num_seqs 32 (the step-3-v2 fix).

## `topfull_low0` vs `full` (paired, ΔnDCG@10 with 95% CI)

| domain | ΔnDCG@10 [95% CI] | decode tokens saved | wall-clock vs full |
|---|---|---|---|
| biology | −0.0080 [−0.041, +0.023] | 71.5% | **+41.3% faster** |
| earth_science | −0.0123 [−0.047, +0.020] | 74.1% | **+45.3% faster** |
| economics | −0.0075 [−0.050, +0.032] | 75.5% | **+44.6% faster** |

Every pre-registered go/no-go criterion clears, on all three domains: accuracy CI includes 0, token savings well
above the 60% bar, and — for the first time in this project — wall-clock is actually *faster* than full
reasoning, not slower (Steps 2 and 3 were both slower). 88.9% of windows per domain stop immediately (the 8 of 9
non-top windows), matching the policy design exactly.

## `topfull_low256` vs `full` — does not work

| domain | ΔnDCG@10 [95% CI] | decode tokens saved | wall-clock vs full |
|---|---|---|---|
| biology | −0.0049 [−0.022, +0.012] | 42.0% | −2.6% (slower) |
| earth_science | −0.0028 [−0.033, +0.024] | 44.2% | −4.2% (slower) |
| economics | **−0.0374 [−0.064, −0.014]** | 46.9% | −14.0% (slower) |

Wall-clock is worse than full on all three domains, and economics shows a real accuracy loss (CI entirely
negative, not just noisy). The forced-answer call a non-zero low-window budget still needs costs more than the
256-token budget saves. `topfull_low0` — skipping lower windows' reasoning entirely, with no budget to force an
answer for — is the policy that actually works.

## Reading

1. **The position-aware budget is confirmed for real, not just in Step 1's offline replay.** This is now the
   project's strongest, most defensible result (see `docs/RWS_PROJECT_STATUS.md`).
2. **Zero beats a small budget for the lower windows.** `topfull_low256`'s failure narrows Phase 2 to one
   question: can the *top* window's own ~560–636-token budget be cut further with the within-window
   ranking-agreement stop rule, without giving back the accuracy or wall-clock win `topfull_low0` already has.
3. Caveats carried over from Step 3: n=30/domain (wide CIs), economics' BM25 recall is weak (`ndcg_bm25` ≈ 0.04–0.22
   across bootstrap samples) so its full-reasoning headroom is itself small.

Files: `config.json`, `results.json`, `STATUS`, `<domain>/{bm25_top100.json,evaluation.json}`,
`<domain>/<policy>/{state.json,traces.jsonl.gz}`.
