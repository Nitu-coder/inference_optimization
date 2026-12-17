# Step-1 pilot: findings (ReasonRank-7B, BM25 top-100, 20 queries x 3 BRIGHT subsets, peek every 256 tokens)

Recomputed nDCG@10 matches the Kaggle summaries exactly (`gold_qrels.json` = BRIGHT gold_ids for these queries).

| | biology | earth_science | economics |
|---|---|---|---|
| nDCG@10 BM25 | 0.147 | 0.089 | 0.081 |
| nDCG@10 full reasoning | 0.350 | 0.333 | 0.097 |
| reasoning tokens / window | 582 | 584 | 618 |
| peek sanity (end-peek = real answer) | 0.94 | 0.94 | 0.89 |
| **exact** top-10 settled by half | 7% | 7% | 6% |
| **nDCG** settled by half (top window, oracle) | 70% | 55% | 65% |
| no-think top window, dnDCG [95% CI] | -0.012 [-0.042,+0.013] | -0.022 [-0.063,+0.012] | -0.017 [-0.068,+0.023] |
| stop at 256 tokens, dnDCG | -0.000 [-0.013,+0.015] | -0.004 [-0.024,+0.012] | -0.001 [-0.049,+0.035] |

1. **The exact order keeps changing to the end, but the score does not.** Original GO rule (exact top-10) = NO-GO;
   score-based it is mostly settled by mid-reasoning.
2. **Label-free rules work offline** (`label_free_rules.txt`): "stop when the top-1 (or RBO@10 >= 0.8) agrees with the
   previous peek" skips **41–48%** of top-window reasoning with dnDCG ~0 (CIs within about +-0.015 on biology/earth).
3. **But the peek is too expensive as built**: a full-answer peek costs ~60–100 decode tokens; with ~580-token
   reasoning, peeks cost more than they save (decode_tokens_saved < 0 in all summaries). Needs a 1-token peek.
4. Reasoning is short (~580 tok/window) while each window reads ~10k input tokens: input/prefill dominates cost.
5. Caveats: n=20/subset (wide CIs; no-think vs full is not significantly different either), only the top window's
   stop is evaluated end-to-end, economics reranking barely beats BM25 (weak BM25 recall).

**Next:** 1-token peek (read the first answer token's logits = top-1, which is exactly what the best rule needs),
apply to every window, 100 queries/subset, report wall-clock.
