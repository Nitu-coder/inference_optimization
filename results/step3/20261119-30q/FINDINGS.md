# Step 3 (version 2, prefix caching OFF): biology and earth_science complete, economics stopped at 6/9 windows

Kaggle run `nitugaur/rank-when-stable-step3` version 2, 2026-11-19 06:28 → ~13:05 UTC (stopped by hand).
T4 x2, vLLM 0.10.2 V0, prefix caching off, max_num_seqs 32, 30 queries per subject, BM25 top-100, window 20 / step 10.

The run did **not** restart. The only `Generating <subset> split` lines are at the top of the log (06:37, the
one-time load of all 12 BRIGHT subsets). At the time it was stopped it was on economics / full, window 6 of 9.
Economics `full` (6/9 windows) is saved here but has no evaluation.

## Results (30 queries each; nDCG@10 and Δ with paired-bootstrap 95% CIs)

### biology (BM25 0.129)
| policy | nDCG@10 | Δ vs full | mean reasoning tok | decode tok saved | wall-clock vs full |
|---|---|---|---|---|---|
| full | 0.284 | – | 560 | – | 1,139 s |
| adaptive_top1_p2_d128 | 0.282 | −0.002 [−0.021, +0.018] | 280 | 42% | 2.4× slower |
| fixed256 | 0.278 | −0.005 [−0.026, +0.016] | 256 | 47% | 2% slower |
| adaptive_top3_p2_d128 | 0.288 | +0.005 [−0.013, +0.022] | 347 | 26% | 2.9× slower |
| fixed384 | 0.294 | +0.010 [−0.002, +0.025] | 380 | 28% | 13% slower |

### earth_science (BM25 0.088)
| policy | nDCG@10 | Δ vs full | mean reasoning tok | decode tok saved | wall-clock vs full |
|---|---|---|---|---|---|
| full | 0.305 | – | 591 | – | 1,296 s |
| adaptive_top1_p2_d128 | 0.307 | +0.002 [−0.029, +0.029] | 286 | 44% | 2.6× slower |
| fixed256 | 0.299 | −0.007 [−0.035, +0.018] | 256 | 49% | 8% slower |
| adaptive_top3_p2_d128 | 0.312 | +0.006 [−0.031, +0.043] | 388 | 22% | 3.5× slower |
| fixed384 | 0.312 | +0.006 [−0.018, +0.026] | 382 | 31% | 20% slower |

Adaptive vs fixed at a similar budget:
* adaptive_top1 (≈280 tok) − fixed256: biology +0.003 [−0.013, +0.021], earth_science +0.008 [−0.005, +0.022]
* adaptive_top3 (≈350–390 tok) − fixed384: biology −0.005 [−0.019, +0.005], earth_science +0.000 [−0.036, +0.033]

## Reading
1. **Confirmed on both subjects:** about half of the reasoning can be cut (fixed256 / adaptive_top1: 42–49% fewer
   decode tokens) with no measurable nDCG@10 loss; every CI includes 0.
2. **The adaptive stop rule does not beat a fixed cap of the same size.** The differences are ≤ 0.01 and all CIs include 0.
3. **No wall-clock gain on T4.** Without prefix caching every extra generate call re-prefills ~10k-token prompts
   (~50–60 s per call for 30 prompts), so the peek policies are 2.4–3.5× slower. Even the fixed caps are a bit slower,
   because forcing the answer is a second call. Decoding is only a small part of the time.
4. This points to the position budget (`topfull_low0`): lower windows answer in one call with no thinking, so they
   should be faster than full in wall-clock as well as in tokens. See
   `results/step1/20261118-1137-pilot20/POSITION_BUDGET.md`; confirm with `notebooks/rws_step3b_position_kaggle.ipynb`.

Files: `config.json`, `results.json` (biology, earth_science), `<subject>/evaluation.json`,
`<subject>/<policy>/{state.json, traces.jsonl.gz}`, `run_log_summary.txt` (timestamped progress lines from the Kaggle log).
