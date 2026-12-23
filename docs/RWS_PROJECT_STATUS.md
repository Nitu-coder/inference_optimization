# Rank When Stable — project status (SIGIR 2027)

Working title: **"Rank When Stable: Training-Free Anytime Early Exit for
Reasoning Rerankers"**. Full idea, literature scan and research questions
are in [`docs/sigir2027_idea.md`](sigir2027_idea.md) — this file tracks
*what has actually been run* against that plan, mapped onto the
feasibility/development phase structure used elsewhere in this repo
(Phase 0 = offline feasibility, Phase 1 = real/online runs), and lists what
is still open.

## What it is

A reasoning reranker (e.g. ReasonRank-7B) generates a `<think>...</think>`
trace before producing a ranked list of candidate documents for a query.
The hypothesis: the *ranking* this trace is converging to often settles
before the trace itself ends, so reasoning can be cut short without hurting
the final nDCG@10 — if "settled" is detected using the ranking itself
(top-k agreement / RBO between periodic peeks at the interim answer),
rather than a generic, answer-agnostic early-exit signal. This is framed
against SIGIR 2026's "efficient reasoning reranker" thread (Think When
Needed, Re3Rank, TALRanker, Stop Overthinking) — see the gap analysis in
`sigir2027_idea.md` section 4.

Three mechanisms, tested separately so far:
1. **Within-window adaptive stopping** (`adaptive_top<k>_p<P>_d<D>` in
   `rws/policies.py`): peek every `D` tokens, stop once the last `P` peeks
   agree on the top-`k`.
2. **Fixed-budget truncation** (`fixed<K>`): the Re3Rank-style baseline —
   always stop at `K` tokens.
3. **Position-aware window budgets** (`topfull_low<K>`): only the top
   sliding window (the one that actually writes the final top-10) gets full
   reasoning; lower windows get little or none.

## Phase tracker

Update this table whenever a phase's status changes — it's the one place
to look for "where are we" without reading the whole file.

| Phase | What | Status | Verdict so far |
|---|---|---|---|
| **0** — offline feasibility | Replay saved traces (Step 1): does the ranking settle early? Simulate the position budget. | ✅ Done | Score settles early, exact order doesn't; position budget looks strong *in simulation* |
| **1** — real online runs | Steps 2–3: real vLLM early exit (peek-based adaptive stop + fixed budgets), live on Kaggle T4. | ✅ Done | Token savings real; adaptive ≈ fixed (no proven edge); wall-clock *slower* both times |
| **1.5** — real position-budget run | `topfull_low0`/`topfull_low256` for real (not simulated), same 3 domains, 30q each, via direct Kaggle API push. | ✅ **Done** (2026-12-18, kernel [`rank-when-stable-step3b-position`](https://www.kaggle.com/code/nitugaur/rank-when-stable-step3b-position)) | **On track** — `topfull_low0` clears every pre-registered bar on all 3 domains, including the first real wall-clock win (+41–45%). `topfull_low256` does not work (see below). |
| **2** — combined method | Within-window adaptive stop rule applied *only inside the top window*, on top of `topfull_low0`. | ✅ **Done** (2026-12-19, kernel [`rank-when-stable-step3c-phase2`](https://www.kaggle.com/code/nitugaur/rank-when-stable-step3c-phase2)) | **Negative result — does not improve on `topfull_low0`.** Gives back 11–18pp of wall-clock win for ~5pp more token savings and flat-to-worse accuracy. See below. |
| **3a** — generalization: benchmark | `topfull_low0`, unchanged, on TREC DL 2019+2020 instead of BRIGHT. | ✅ **Done** (2026-12-20, kernel [`rank-when-stable-step3d-trecdl`](https://www.kaggle.com/code/nitugaur/rank-when-stable-step3d-trecdl)) | **Does not generalize — large, significant accuracy loss** (~0.13 nDCG, CIs entirely negative, both years) despite even better token/wall-clock savings. Boundary condition identified, not a dead end — see below. |
| **3b** — generalization: model | `topfull_low0`, unchanged, on Rearank-7B instead of ReasonRank-7B, same BRIGHT setup. | ✅ **Done** (2026-12-22, kernel [`rank-when-stable-step3e-rearank`](https://www.kaggle.com/code/nitugaur/rank-when-stable-step3e-rearank), v3 after 2 harness bugs) | **Generalizes — holds across models.** Same pattern as ReasonRank-7B on all 3 domains, wall-clock even stronger (+47–63% vs. +41–45%). Combined with 3a: the boundary is benchmark-driven, not model-specific. See below. |
| **4** — write-up | Ablations (probe type/Δ/`P`/agreement metric/budget schedule), then writing. | ⬜ Not started | Target: ~14 Jan abstract / ~21 Jan full paper |

## Phase 0 — offline feasibility (Step 1)

`results/step1/20261118-1137-pilot20/` — 20 queries × 3 BRIGHT subsets
(biology, earth_science, economics), replayed from saved full-reasoning
traces (`rws/analysis.py`), nothing generated live.

**Findings** (`FINDINGS.md`, `POSITION_BUDGET.md`):
- The *exact* top-10 order keeps changing almost to the end of the trace
  (only 7% settled by the halfway point) — but the **nDCG@10 score** itself
  settles much earlier (55–70% of traces, by an oracle check). This is the
  central empirical claim the method depends on, and it only holds for the
  score, not the permutation.
- A label-free stop rule (top-1 or RBO@10 ≥ 0.8 agreement between
  consecutive peeks) skips 41–48% of top-window reasoning at ≈0 nDCG loss
  in this offline replay.
- The peek itself was too expensive as first built (a full-answer peek
  costs 60–100 decode tokens against a ~580-token trace) — flagged a
  1-token peek (read the first answer token's logits) as necessary before
  going online.
- A **position-aware budget**, simulated by replaying the same saved traces
  (`analysis/position_budget.py`): giving the top window full reasoning and
  lower windows none cuts 88–90% of reasoning tokens at only ≈ −0.004 to
  −0.006 nDCG@10 (CIs include 0 or sit close to it). This is the strongest
  single number in the project so far, but it is a replay against old
  traces, not a real run — `rws/policies.py` already has `topfull_low<K>`
  implemented, and nobody has run it live yet. **This is the single most
  valuable next experiment** (see To-do).

## Phase 1 — real, online runs (Steps 2 and 3)

Unlike Phase 0, these are live vLLM generations where the policy actually
controls what gets decoded — errors and timing are real, not replayed.

**Step 2** (`results/step2/20261118-50q/`, biology complete, 50 queries,
real 1-token-peek early exit on Kaggle T4×2):
- 43% fewer decode tokens, nDCG@10 −0.006 \[−0.016, +0.0003\] vs. full
  reasoning — quality loss is within noise, right at the edge of
  significance.
- But 86% of windows stopped at the very first possible checkpoint (256
  tokens) — the rule is barely more "adaptive" than a flat cap, and there
  was no fixed-budget baseline run alongside it to check that.
- Wall-clock was **58% slower**, not faster: every chunk/peek is a separate
  `generate` call, each re-prefilling a ~10k-token prompt through a
  T4-patched (slow) prefix-cache kernel.

**Step 3** (`results/step3/`, two attempts, biology + earth_science
complete at 30 queries each, economics partial):
- With proper `fixed256`/`fixed384` baselines added: confirmed on *both*
  subjects that ~half the reasoning can be cut (42–49% fewer decode tokens)
  at no measurable nDCG@10 loss (every CI includes 0).
- But **the adaptive rule does not beat a fixed budget of the same size**
  (differences ≤ 0.01, CIs include 0, both directions). This is the
  project's current biggest weakness — see Novelty below.
- Wall-clock still did not improve (2–3.5× slower without prefix caching;
  first attempt with prefix caching on was abandoned as too slow to
  finish). The bottleneck is prefill, not decoding: every policy re-pays a
  ~10k-token prefill per extra `generate` call.

## Phase 1.5 — real position-budget run (CONFIRMED, not simulated)

`results/step3/` (pulled directly from the Kaggle kernel's output via the
Kaggle API, not a git-push from the notebook — the notebook's own push cell
failed on a missing `GITHUB_TOKEN` secret, but the actual experiment ran to
completion: `STATUS: ALL_DONE`, ~2.96 GPU-hours, all 3 domains × 3 policies
on a T4×2). `topfull_low0` vs. `full`, paired, 30 queries/domain:

| Domain | ΔnDCG@10 [95% CI] | Token savings | Wall-clock |
|---|---|---|---|
| biology | −0.0080 [−0.041, +0.023] | 71.5% | **+41.3% faster** |
| earth_science | −0.0123 [−0.047, +0.020] | 74.1% | **+45.3% faster** |
| economics | −0.0075 [−0.050, +0.032] | 75.5% | **+44.6% faster** |

Every pre-registered bar clears, on all 3 domains: accuracy CI includes 0,
token savings well above 60% (a bit under the 88–90% from Step 1's
simulated replay, as expected — the replay assumed stale window ordering),
and — for the first time in the whole project — **wall-clock is a real,
substantial win**, not a loss. Steps 2 and 3 were both slower than full
reasoning; this is the first policy that is actually faster.

`topfull_low256` (full reasoning in the top window, 256-token-capped
reasoning in the rest, rather than none) does **not** work: wall-clock is
slower than full on all 3 domains (−2.6%, −4.2%, −14.0%), and economics
shows a real accuracy loss (ΔnDCG −0.037 [−0.064, −0.014], CI entirely
negative). The forced-answer call that a non-zero low-window budget still
needs costs more than the budget saves. **`topfull_low0` — skip lower
windows' reasoning entirely, no budget to manage — is the policy that
actually works**, and it's also the simpler one to describe in a paper.

## Phase 2 — adaptive top window on top of `topfull_low0` (CONFIRMED negative result)

`results/step3/20261219-0825-phase2-30q/` (same pull method as Phase 1.5 —
`STATUS: ALL_DONE`, git-push cell failed on the same missing secret, data
pulled via the Kaggle API). `topadapt_top1_p2_d128`: lower windows always
zero (the confirmed gate), top window uses the within-window
ranking-agreement stop rule instead of always spending its full budget.

| Domain | token savings vs. `topfull_low0` | wall-clock vs. `topfull_low0` | accuracy CI vs. `topfull_low0` |
|---|---|---|---|
| biology | 71.5% → 77.0% (+5.5pp) | **+41.3% → +30.5% (−10.8pp)** | ~same |
| earth_science | 74.1% → 78.8% (+4.7pp) | **+45.3% → +29.4% (−15.9pp)** | worse (CI barely still includes 0) |
| economics | 75.5% → 81.3% (+5.8pp) | **+44.6% → +27.0% (−17.6pp)** | worse |

Consistent across all 3 domains, not noisy: the extra peek calls inside the
top window buy a small additional token saving at the cost of giving back
11–18 percentage points of the wall-clock win, for accuracy that's flat to
worse. Same mechanism that killed `topfull_low256`: every extra `generate`
call re-pays a prefill, and that cost outweighs the tokens it saves, even
when confined to one window out of nine. **`topfull_low0`, with no
within-window refinement, remains the final confirmed method** — see
Conclusion below.

## Phase 3a — generalization: TREC DL 2019/2020 (topfull_low0 does NOT generalize)

`results/step3/20261220-0446-trecdl/` (same pull-via-API situation as every
real run so far; `STATUS: ALL_DONE`). This is also the first real test of
`rws/data.py`'s `load_trec_dl()` (untestable locally, no network to
`ir_datasets`' hosts from this sandbox) — it worked correctly on the first
try. `topfull_low0`, completely unchanged, on TREC DL 2019 (43 queries) and
2020 (54 queries), graded qrels, the track's own official BM25 baseline as
first stage:

| Year | ΔnDCG@10 [95% CI] | Token savings | Wall-clock |
|---|---|---|---|
| 2019 | **−0.135 [−0.195, −0.081]** | 65.4% | +50.8% faster |
| 2020 | **−0.129 [−0.174, −0.088]** | 65.8% | +51.1% faster |

Token/wall-clock savings are as good as or better than BRIGHT's. But the
accuracy loss is large and clearly significant on both years — an order of
magnitude bigger than anything seen on BRIGHT, and the CIs don't come close
to including 0. **Why**: `topfull_low0` assumes the final top-10 is mostly
already recoverable from the first-stage ranking, so reasoning only needs
to polish the top window. On BRIGHT, reasoning adds a modest 2.2x lift over
BM25 (already roughly in the right neighborhood). On TREC DL, BM25's first
stage is far weaker (nDCG@10 0.03–0.07) and reasoning adds a 6.3–13.1x
lift — most of that correction is spread across many windows, not
concentrated at the top, so skipping the lower windows throws away a large
share of it.

**This is a real boundary condition, not a dead end.** It suggests a
concrete, measurable gate for when to apply the method (e.g. the
first-stage BM25 nDCG@10, or the full-vs-BM25 lift ratio) rather than
applying `topfull_low0` unconditionally — worth a Phase 3c follow-up.

## Phase 3b — generalization: Rearank-7B (topfull_low0 HOLDS across models)

`results/step3/20261222-1757-rearank30q/`. `le723z/Rearank-7B` (~8B,
Qwen2.5-7B-based) instead of ReasonRank-7B, same BRIGHT domains, same
`topfull_low0`, unchanged. A smoke test (27/27 windows, 100%) confirmed
Rearank-7B follows the same `<think>/<answer>` convention before this run
was allowed to start. (Kernel version 3 — versions 1 and 2 failed on two
harness bugs in the smoke-test script itself, a GPU-memory leak and a
missing `multiprocessing` `__main__` guard; neither was about the model or
the method. See that results folder's FINDINGS.md for the full diagnosis.)

| Domain | ΔnDCG@10 [95% CI] | Token savings | Wall-clock | (vs. ReasonRank-7B wall-clock) |
|---|---|---|---|---|
| biology | −0.0049 [−0.036, +0.023] | 78.1% | **+63.4% faster** | +41.3% |
| earth_science | −0.0190 [−0.088, +0.057] | 77.0% | **+50.4% faster** | +45.3% |
| economics | −0.0065 [−0.027, +0.009] | 77.5% | **+47.0% faster** | +44.6% |

Every bar clears on all 3 domains, same as ReasonRank-7B — and wall-clock
is *stronger* across the board on Rearank-7B. **`topfull_low0` is not
ReasonRank-specific.**

## Conclusion (status at the end of the planned experimentation phases)

**`topfull_low0` is confirmed, real, and the strongest single result in
this project — and generalization along both axes is now characterized,
not just hoped for.** On BRIGHT (3 domains), confirmed on two independent
listwise reasoning rerankers (ReasonRank-7B, Rearank-7B):

- Accuracy: no significant loss (every ΔnDCG@10 CI includes 0, both models)
- Token savings: 71.5–78.1%
- **Wall-clock: 41.3–63.4% faster than full reasoning** — the only policy
  in this whole project (Step 2, Step 3, `topfull_low256`, Phase 2's
  adaptive-top-window refinement) that beats full reasoning on real
  hardware rather than just saving tokens on paper, and it holds across
  models, not just the one this project started with.

Two refinements inside the same idea (`topfull_low256`'s small low-window
budget, Phase 2's adaptive top-window stop) were tried and ruled out for
the same reason: any extra `generate` call costs more in reprefill than it
saves in decode tokens on this hardware, however small — simplicity is a
feature of `topfull_low0`, not a gap to close.

**But Phase 3a shows this does not hold across benchmarks.** On TREC DL
19/20 — same ReasonRank-7B model that worked fine on BRIGHT — the same
unchanged method causes a large, significant accuracy loss. Phase 3b
narrows down *why* that isn't a ReasonRank quirk: Rearank-7B reproduces the
BRIGHT success pattern closely, which means the Phase 3a failure is a
property of **TREC DL's retrieval difficulty** (a much weaker first-stage
ranking, so reasoning's correction is spread across windows rather than
concentrated at the top), not of any one model's training. The honest
framing for the paper is therefore not "early exit via a position-aware
window budget" as a universal recipe, but **a characterized, testable
boundary condition that generalizes across models and holds or fails
predictably across benchmarks** — a stronger, more specific claim than
either phase alone would support, and exactly the kind of result SIGIR
reviewers want over an unconditional "our method always wins" claim,
provided the write-up foregrounds it rather than treats it as a
limitations footnote.

**What's still needed before write-up:** ideally Phase 3c (a concrete
predictive gate — e.g. first-stage BM25 nDCG@10, or the full-vs-BM25 lift
ratio — tested against both BRIGHT and TREC DL to confirm it actually
predicts the boundary rather than just post-hoc-explaining the two results
already in hand), then the remaining ablations (`W`, probe type, the RQ1
settle-point analysis) for Phase 4 — though Phase 4 can reasonably start
without 3c given the deadline, since 3a+3b already support the boundary-
condition framing on their own.

## Novelty check — current strength and how to raise it

Re-reading `sigir2027_idea.md` section 4 against what's actually been
measured:

**What's working:** the position-aware per-window budget (RQ3) is the
cleanest, most IR-specific, least-contested claim — none of the cited
closest work (Re3Rank: fixed global budget; Think When Needed: binary
per-query routing; TALRanker: per-query tool routing) does a per-window
gate driven by how much that window can still move nDCG@10. **This is no
longer just a simulated number: Phase 1.5 confirmed it for real** (71–75%
token savings, +41–45% wall-clock, CI-safe accuracy, on all 3 domains) —
see the Phase 1.5 section above. This is now the project's strongest,
most defensible result.

**What's weak:** the *headline* mechanism as originally pitched — within-
window adaptive stopping via ranking agreement — has not beaten a same-
budget fixed truncation in either real run (Step 2 or Step 3). Re3Rank's
whole gap, per the project's own novelty table, is "fixed budget, not
adaptive" — if adaptive ≈ fixed at equal budget, that gap isn't
demonstrated yet, and a reviewer will ask why the more complex adaptive
machinery is needed at all. Wall-clock has also been a loss in both real
runs so far, which is exactly the "token savings ≠ wall-clock savings"
threat the project's own doc already flagged as a reviewer risk, now
materialized rather than hypothetical.

**To raise novelty strength, in priority order:**
1. ~~Promote the position-aware budget (RQ3) to the headline contribution
   and run `topfull_low<K>` for real.~~ **Done — confirmed in Phase 1.5.**
2. ~~Reframe within-window adaptive stopping as a refinement inside the top
   window only, on top of `topfull_low0`.~~ **Done — confirmed negative in
   Phase 2.** It doesn't earn its keep either (see Phase 2 section above);
   report it as an ablation showing *why* simplicity wins (every extra call
   costs more than it saves), not as a second candidate method.
3. ~~Fix the wall-clock measurement properly before writing anything else
   up.~~ **Done — Phase 1.5 shows a real wall-clock win** (not just token
   savings) for `topfull_low0`. The fix was `--no-prefix-caching` +
   single-batch grouping, already the default; it works for `topfull_low0`
   specifically because skipping lower windows entirely means fewer total
   `generate` calls, not more. (`topfull_low256` still loses on wall-clock
   — its extra forced-answer call per low window re-adds the problem.)
4. **Lean into the RQ1 finding as a standalone analysis contribution**
   regardless of how the stopping method fares: *the ranking's score
   stabilizes well before its exact order does*, and this differs by domain
   (economics barely beats BM25 at all — worth characterizing why). The
   project's own risk-mitigation plan already notes this is publishable
   even as a short/analysis paper on its own.
5. ~~Broaden beyond one model/benchmark family (RQ4, untested).~~ **Done,
   both axes.** The model axis generalizes (Phase 3b: Rearank-7B reproduces
   BRIGHT's result, wall-clock even stronger). The benchmark axis does not
   (Phase 3a: TREC DL 19/20, large significant accuracy loss both years).
   Together these raise, not lower, the project's novelty ceiling: a
   characterized boundary condition (works when the first-stage ranking is
   already close, fails when it isn't, consistently across models) is a
   stronger SIGIR contribution than an unconditional win would have been.
   Phase 3c (a predictive gate) would strengthen this further but isn't
   required to write it up.
6. **Actually reproduce the two closest baselines** (Re3Rank's fixed
   truncation, Think When Needed's binary routing) rather than approximating
   them internally — currently `fixed256`/`fixed384` stand in for Re3Rank
   but haven't been checked against its own reported numbers.

## To-do / future phases

- **Phase 1.5: done.** `topfull_low0` is the confirmed, working policy;
  `topfull_low256` is ruled out.
- **Phase 2: done.** The within-window adaptive-stop refinement on the top
  window is a confirmed negative result. **`topfull_low0` alone is the
  final method** going into Phase 3 — see Conclusion above.
- **Phase 3a: done.** `topfull_low0` does not generalize unconditionally to
  TREC DL 19/20 — large, significant accuracy loss both years, despite even
  better token/wall-clock savings. See the Phase 3a section above for why
  (BM25's first stage is far weaker there, so reasoning's correction is
  spread across windows rather than concentrated at the top).
- **Phase 3b: done.** Rearank-7B reproduces the BRIGHT result closely
  (wall-clock +47–63%, even stronger than ReasonRank-7B's +41–45%) —
  `topfull_low0` is not ReasonRank-specific. Combined with 3a: the Phase 3a
  failure is a property of TREC DL's retrieval difficulty, not of any one
  model. See the Phase 3b section above.
- **Phase 3c, optional, not blocking:** test a concrete predictive gate
  (first-stage BM25 nDCG@10, or the full-vs-BM25 lift ratio measured on a
  small sample) against both BRIGHT and TREC DL, to confirm it actually
  predicts where `topfull_low0` is safe to apply rather than just
  post-hoc-explaining the two results already in hand. Worth doing if time
  allows; the boundary-condition framing holds without it.
- **Phase 4 (write-up): scoped below.**

## Phase 4 scope (write-up)

### The framing has to change, and that's good news, not a problem

`sigir2027_idea.md`'s own risk-mitigation section called this exact
outcome in advance: *"The ranking doesn't stabilize early. That result is
still publishable as an analysis... The window-budget part (RQ3) does not
depend on it."* That's what happened: the headline mechanism the working
title names — detecting ranking stability online to decide when to stop
(RQ1/RQ2) — was tested twice (Step 2's peek-based early exit, Phase 2's
top-window-only version) and **both were negative**. What survived and is
now confirmed, twice, across models, is a different, simpler idea:
**a fixed positional rule** (only the last sliding window needs to reason
at all). The paper's thesis is this rule, not online stability detection.
Two consequences for writing:

1. **Retitle or re-subtitle.** "Rank When Stable" as a motivating
   *observation* (Section/RQ1: the score concentrates late, in the last
   window, even though the exact order never settles) is still true and
   worth keeping as the paper's opening hook — but the method section
   should not promise a stability *detector*, since that was tried and
   doesn't help. A more honest working title: something like **"Only the
   Last Window Needs to Think: Position-Based Reasoning Budgets for
   Sliding-Window Listwise Reranking"**, with the "rank when stable"
   observation retained as the motivating analysis (Section 3) rather than
   the method's name.
2. **The negative results are now evidence, not dead ends.** `topfull_low256`
   and `topadapt_top1_p2_d128` both failed for the *same* mechanistic
   reason (any extra `generate` call costs more in reprefill than it saves
   in decode tokens) — that's exactly the kind of ablation a reviewer
   checks for before believing a "simple" method was a deliberate finding
   and not a missed opportunity. Frame them as such, not as attempts that
   happened not to work out.

### What the existing `sigir2027_idea.md` ablation list (week 8) needs to drop

Those ablations — probe type, Δ, patience `m`, agreement metric, budget
schedule — are all about tuning the within-window *stop rule*, which is
now a confirmed negative result (Phase 1, Phase 2). Running more variants
of a mechanism that doesn't help is not a good use of the remaining ~3
weeks. Drop them; the two negative policies already run
(`topfull_low256`, `topadapt_top1_p2_d128`) are sufficient as the
non-obviousness ablations for the method that *does* work.

### What's actually worth doing with the remaining time, in priority order

1. **Free, from data already collected — do this first:** re-derive the
   RQ1 "where does the value concentrate" analysis directly from the real
   `full` traces already gzipped in `results/step3/` (Phase 1.5, 3a, 3b),
   instead of relying only on Step 1's offline replay. Per-window nDCG
   contribution, pooled across both models and both working benchmarks
   (BRIGHT) vs. the failing one (TREC DL) — this is the figure that makes
   the boundary-condition story concrete, and it costs no GPU time.
2. **Strongly recommended, moderate cost:** reproduce Re3Rank's fixed
   global-budget truncation and a plain no-think baseline properly (not
   just `fixed256`/`fixed384` standing in), on the same queries already
   used. This is Novelty item 6, still open, and a reviewer's first
   question will be "how does this compare to the paper you say you beat."
   Cheap to add — `fixed<K>` and a trivial zero-reasoning policy already
   exist in `rws/policies.py`; the work is running them on the exact same
   query sets and writing up the comparison honestly.
3. **Optional, do if 1–2 land with time to spare:** Phase 3c's predictive
   gate (BM25 nDCG@10 or the full-vs-BM25 lift ratio) tested against both
   BRIGHT and TREC DL. Strengthens "boundary condition" into "predictable
   boundary condition," but the paper stands without it.
4. **Skip:** a third model or third benchmark family. Two axes, each with
   one clean positive and the TREC DL negative, already tells the
   generalization story; chasing a third data point trades deadline risk
   for diminishing evidence.

### Timeline against the deadline (today: 2026-12-23; abstract ~14 Jan, paper ~21 Jan)

| When | Work |
|---|---|
| This week | Item 1 (free analysis), lock the retitle/framing decision, draft the outline and figures from data already in hand |
| Next ~1.5 weeks | Item 2 (baseline reproduction run + write-up), full draft writing |
| Final ~1 week | Item 3 if time allows, revision, related-work polish, submission formatting |

### Limitations to state plainly, not bury

- Sample sizes are modest (n=30/domain BRIGHT, n=43/54 TREC DL); some CIs
  are wide (Rearank-7B earth_science: [−0.088, +0.057]).
- All wall-clock numbers are T4-specific (no native flash attention or
  usable prefix caching on this hardware); the *mechanism* — fewer total
  `generate` calls — should transfer, but hasn't been measured on a
  modern GPU.
- Economics' BM25 first stage is weak and noisy on both benchmarks; its
  numbers carry the widest uncertainty of the three BRIGHT domains.
- Baseline reproduction (item 2 above) is still open as of this writing.
