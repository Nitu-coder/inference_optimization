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
| **3** — generalization (RQ4) | Carry **`topfull_low0`** (the final confirmed method — see Conclusion below) to a pointwise reranker (Rank1-7B) + TREC DL19/20. | ⬜ Not started | Ready to start |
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

## Conclusion (end of the experimentation phases, before write-up)

**The confirmed method is `topfull_low0`**: in a sliding-window listwise
reasoning reranker, give the final window (the one that actually produces
the top-10) its full reasoning budget, and skip reasoning entirely in every
other window. No adaptive stopping, no per-window budget to tune — the
simplest version is the one that works. Confirmed for real (not simulated)
on ReasonRank-7B across 3 BRIGHT domains, 30 queries each:

- Accuracy: no significant loss (every ΔnDCG@10 CI includes 0)
- Token savings: 71.5–75.5%
- **Wall-clock: 41.3–45.3% faster than full reasoning** — the first real
  speed win in the whole project; every other policy tried (Step 2's
  1-token-peek early exit, Step 3's fixed/adaptive budgets, `topfull_low256`,
  and Phase 2's adaptive-top-window refinement) was slower than full on
  real hardware despite saving tokens.

Two refinements were tried and explicitly ruled out, both for the same
reason: **any extra `generate` call costs more in reprefill than it saves
in decode tokens**, on this hardware, however small the call. A non-zero
budget for low windows (`topfull_low256`) and an adaptive stop rule for the
top window (`topadapt_top1_p2_d128`) each added exactly one extra call
somewhere and each gave back wall-clock gains for little or no accuracy
benefit. This is now a load-bearing empirical finding for the paper, not
just an implementation detail: it argues *for* the simplicity of
`topfull_low0` as a feature, not a limitation still to be fixed.

**What's still needed before this is a full paper** (per Novelty item 5):
generalize beyond one reranker (ReasonRank-7B) and one benchmark family
(BRIGHT) — Phase 3 — and run the remaining ablations (`W`, probe type, the
RQ1 settle-point analysis) for Phase 4's write-up.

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
5. **Broaden beyond one model/benchmark family (RQ4, untested)**: everything
   so far is ReasonRank-7B on BRIGHT subsets with n=20–30 per domain (wide
   CIs). Add at least one pointwise reranker (Rank1-7B) and TREC DL19/20
   before claiming generality.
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
- **Phase 3 (generalization, RQ4), next:** run `topfull_low0` (unchanged —
  nothing left to tune) on a pointwise reranker (Rank1-7B) and on TREC
  DL19/20, to answer whether the position-budget effect is ReasonRank- or
  BRIGHT-specific.
- **Phase 4 (write-up):** once Phase 3 lands, follow the existing 10-week
  timeline in `sigir2027_idea.md` (ablations on `W`, probe type, the RQ1
  settle-point analysis — `topfull_low256` and `topadapt_top1_p2_d128` are
  now two of those ablations, already run — then writing) toward the
  ~14 Jan abstract / ~21 Jan full-paper deadline.
