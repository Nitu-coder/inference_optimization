# Step 2: online early exit (1-token peek), 50 queries/domain, Kaggle T4 x2

Run: `nitugaur/rank-when-stable-step2`, started 2026-11-18 12:25 UTC, stopped at Kaggle's 12 h limit.
Settings: ReasonRank-7B, fp16, TP=2, vLLM 0.10.2 (V0), prefix caching ON (T4 tile patch), delta=128, min_peeks=2.

| Domain | Status |
|---|---|
| biology | complete (full + early exit + compare) |
| earth_science | full reasoning complete; early exit got through 4 of 9 windows |
| economics | not started |

## Biology (50 queries, 450 windows)

| metric | value |
|---|---|
| nDCG@10 BM25 | 0.093 [0.041, 0.153] |
| nDCG@10 full reasoning | 0.205 [0.126, 0.286] |
| nDCG@10 early exit | 0.198 [0.120, 0.280] |
| Δ early exit − full (paired) | **−0.006 [−0.016, +0.0003]** |
| windows stopped early | 97% |
| decode tokens saved | **43%** (299,560 → 170,822) |
| peek tokens as a share of early-exit decode | 2.1% |
| wall-clock | full 5,964 s, early exit 9,411 s (**58% slower**) |

## What this means

1. **Token savings are real, and quality is about the same.** 43% fewer decode tokens, with nDCG down 0.6 points. The confidence interval only just includes 0.
2. **The stop rule is not really adaptive.** 86% of windows stop at the first possible point, 256 tokens (2 peeks × 128). The rule behaves almost like a fixed cap of 256 tokens. Without a fixed-budget baseline we can't claim that the adaptive part helps.
3. **Wall-clock is worse on T4.** Every 128-token chunk and every peek is a separate `generate` call. It has to re-prefill the prompt through the patched (smaller-tile, slower) T4 prefix-prefill kernel, and a whole batch waits for its slowest request. Early-exit window time grew from 621 s to 2,275 s over the biology run. On earth_science it went above 3,000 s per window, while the full-reasoning baseline took about 1,000 s per window.

## Next steps

- Add **fixed-budget baselines** (cap at 128/256/384 tokens) on the same queries. The paper needs adaptive ≥ fixed at an equal token budget.
- Make the rule stricter, so that it decides per window: min_peeks=3, or agreement on the top-3, or delta=64.
- Fix the wall-clock problem: generate in **one call** with a logits-processor or stop-string hook, or use the HF backend with KV-cache cropping. Alternatively, report token savings plus latency on a GPU where prefix caching works natively (cc ≥ 8).
