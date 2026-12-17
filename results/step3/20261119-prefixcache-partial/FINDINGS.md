# Step 3, first attempt (prefix caching ON): partial, cancelled after ~2.5 h

Kaggle run `nitugaur/rank-when-stable-step3` version 1, 2026-11-19 03:53 → 06:26 UTC.
Settings: T4 x2, vLLM 0.10.2 V0, prefix caching on (small-tile T4 patch), max_num_seqs 16, 30 queries, KV cache 144,816 tokens.

The run did not restart. The `Generating <subset> split` lines are the one-time load of all 12 BRIGHT subsets.
It was cancelled because it was too slow to fit 3 domains × 5 policies into 12 h.

## Biology, 30 queries (finished policies)

| policy | nDCG@10 [95% CI] | Δ vs full | decode tokens | mean reasoning tokens | seconds |
|---|---|---|---|---|---|
| full | 0.286 [0.177, 0.409] | – | 174,059 | 546 | 3,759 |
| adaptive_top1_p2_d128 | 0.301 [0.190, 0.425] | **+0.016 [−0.004, +0.039]** | 103,153 (**−41%**) | 281 | 3,824 |

fixed256 finished only 2 of 9 windows (340 s and 362 s per window).

## Why the wall-clock did not drop

The vLLM progress bars show that the first call of every group runs at ~190–260 input tok/s. Later calls on the same,
now-cached prompts run at 4,000–12,000 tok/s, and decoding runs at ~150–190 tok/s for 16 sequences.

So time goes into the first prefill, not into decoding. All prompts share the ReasonRank system prompt, so it is
always cached, and every prompt is then prefilled by the patched small-tile prefix-prefill Triton kernel, which is very
slow on T4. Every policy pays this cost once per window, so the ~40% decode saving does not show up in wall-clock.
Step 1, with prefix caching off, took ~116 s per window for 20 queries; here it was ~400 s for 30.

**Fix for the next run:** prefix caching off, and max_num_seqs back to 32.
