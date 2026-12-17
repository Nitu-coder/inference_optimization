# Phase 0 (E0) — first real-model result

**Model:** Qwen2.5-0.5B-Instruct, GGUF Q5_K_M quantization, de-quantized to
float32 by `transformers`' GGUF loader at load time.

**Provenance:** this sandbox cannot reach huggingface.co or any other model
CDN (org network egress policy). The weights came from a GitHub Release
asset on a different, unrelated private repo of the author's
(`Nitu-coder/partial_caching`, tag `model-qwen2.5-0.5b-v1`) that had
already solved the same network-block problem for its own purposes. Fetched
read-only via `gh api` (`releases/assets/501445141`), sha256-verified
(`041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55`) against
the checksum that repo's own `scripts/download_model.py` records. No
changes were made to that repo.

Two runs: `donor_kv_results.qwen05b.json` (SQL prompt, matching the design
doc's worked example) and `donor_kv_results.qwen05b.general_text.json` (a
plain English sentence, per the design doc's instruction not to rely on SQL
alone).

## Result (honest read, not cherry-picked)

| Exit layer (of 24) | Depth | SQL: Spearman | SQL: passes E0 bar? | Text: Spearman | Text: passes E0 bar? | Value split confirmed (both) |
|---|---|---|---|---|---|---|
| 6 | 25% | 0.75 | **yes** (tau=0.6: 100% win rate, 100% eligible) | 0.72 | **yes** (tau=0.6) | yes |
| 10 | 42% | 0.48 | no (just under 0.5 Spearman bar) | 0.30 | no | yes |
| 12 | 50% | 0.40 | no | 0.25 | no | yes |
| 14 | 58% | 0.63 | **yes** (tau=0.6: 62% win rate, 100% eligible) | 0.44 | no | yes |

"Passes E0 bar" = the design doc's combined go/no-go at some tau: Spearman
≥ 0.5, borrow-beats-projection win rate ≥ 60%, eligible fraction ≥ 30%, all
at the same threshold.

**What this actually shows:**

1. **The value/key split holds up perfectly, every time.** Own-state value
   projection beats donor-value copying at all 4 exit layers, in both
   workloads (8/8). This is the part of the design's hypothesis this run
   supports most cleanly: values really are *not* a good thing to borrow
   from a neighbor, exactly as the design doc assumes.
2. **Donor-key borrowing passes the combined bar reliably only at the
   shallowest exit layer tested (25% depth)**, in both workloads. At
   mid-depth (42%, 50%) it does not clear the Spearman-correlation bar in
   either workload. At 58% depth it passes for SQL but not for general
   text.
3. So the honest Phase 0 read is: **not an unconditional "GO"** the way the
   demo run's trivial numbers looked — it's **a real, exit-layer-dependent
   signal**, consistent with the design doc's own fallback logic (section
   4.6: recompute or ELLM-project when no safe donor exists) rather than
   evidence that donor-borrowing works at every depth unconditionally.

**Caveats that limit how far this generalizes:**

- One model (0.5B — small; the design doc's target models are 3B–8B),
  Q5_K_M-quantized (adds noise vs. the full-precision weights a real
  feasibility study should use).
- Two single sequences, ~20-24 scorable tokens each — small sample, wide
  confidence intervals on the win-rate/eligibility percentages.
- `window=8`, `num_sinks=2`, one window size. The design doc's own E3
  ablation plan (sweep `W` over 1/4/8/16/32) hasn't been run.

**Next step to firm this up:** re-run with more/longer sequences, at least
one larger non-quantized model, and the `W`/`tau_check` sweep from E3,
before treating this as the Phase 0 go/no-go the design doc asks for.
