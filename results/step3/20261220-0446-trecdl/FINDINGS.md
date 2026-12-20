# Step 3d (Phase 3, generalization axis 1: TREC DL 2019/2020) — topfull_low0 does NOT generalize

Pulled directly from Kaggle via the API, same situation as every prior phase: the notebook's git-push
cell failed (no `GITHUB_TOKEN` secret on this API-pushed kernel), but the actual experiment finished
cleanly: `STATUS: ALL_DONE`. This run is also the first real validation of `rws/data.py`'s `load_trec_dl()`
-- untestable locally (no network to `ir_datasets`' data hosts from this sandbox) -- and it worked
correctly on the first try: both years loaded, ran, and evaluated without incident.

ReasonRank-7B, `topfull_low0` **unchanged** (nothing tuned -- this is the exact method confirmed in
Phase 1.5/ruled final after Phase 2), on TREC DL 2019 (43 judged queries) and 2020 (54 judged queries),
graded qrels (0-3), first stage = the track's own official BM25 baseline run (not a self-built index).

## `topfull_low0` vs `full` (paired, ΔnDCG@10 with 95% CI)

| year | ΔnDCG@10 [95% CI] | decode tokens saved | wall-clock vs full |
|---|---|---|---|
| 2019 | **−0.1348 [−0.195, −0.081]** | 65.4% | +50.8% faster |
| 2020 | **−0.1292 [−0.174, −0.088]** | 65.8% | +51.1% faster |

Token savings and wall-clock are both *strong* -- in fact wall-clock is better than any BRIGHT domain
saw (+50–51% vs. +41–45%). **But the accuracy CIs are entirely negative, with a large effect size**: ~0.13
nDCG points lost, an order of magnitude bigger than anything seen on BRIGHT (worst case there was
`topfull_low256`'s −0.037 on economics, and that policy was already ruled out). This is not noise — both
years agree, and the CIs don't come close to including 0.

## Why: TREC DL needs far more reasoning-driven correction, spread across more windows

| | full nDCG@10 | BM25 nDCG@10 | lift from reasoning |
|---|---|---|---|
| TREC DL 2019 | 0.414 | 0.066 | **6.3x** |
| TREC DL 2020 | 0.354 | 0.027 | **13.1x** |
| BRIGHT biology (for comparison) | 0.284 | 0.129 | 2.2x |

`topfull_low0`'s working assumption is that the final top-10 is mostly already BM25-recoverable, and
reasoning only needs to confirm/polish it in the top window -- lower windows' candidates are a light
touch-up at most. On BRIGHT that assumption roughly holds (reasoning adds a modest 2-3x lift over a
BM25 baseline that's already in the right neighborhood). On TREC DL, BM25's first-stage ranking is far
weaker (nDCG@10 of 0.03-0.07), and reasoning does 6-13x more total work to recover a good ranking --
work that is **not concentrated in the top window**, since a passage that genuinely deserves a top-10
slot can start much further down a much worse initial ranking. Skipping reasoning in the lower windows
throws away a large share of that total correction.

## Reading

**`topfull_low0` does not generalize unconditionally -- it has a real, now-characterized boundary
condition.** It works when the first-stage ranking is already reasonably close to correct (BRIGHT); it
fails, with a large and significant accuracy cost, when the first-stage ranking is weak enough that most
of reasoning's value is spread across many windows rather than concentrated at the top (TREC DL). This is
a genuinely useful result for the paper, not just a negative one: it turns "skip the lower windows" from
an unconditional recipe into a conditional one, and gives a concrete, measurable signal for *when* to
apply it (e.g. BM25 nDCG@10 of the first-stage run, or the full-vs-BM25 lift ratio, as a per-query or
per-dataset gate) -- worth exploring as a Phase 3b follow-up rather than abandoning the method.

Files: `config.json`, `results.json`, `STATUS`, `<year>/{bm25_top100.json,evaluation.json}`,
`<year>/<policy>/{state.json,traces.jsonl.gz}`.
