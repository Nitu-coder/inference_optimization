# Donor-Based KV Hole Filling — Phase 0

Offline feasibility experiment (E0 in the design doc): is a nearby "donor"
token's deep-layer key a better substitute for an early-exited token's
never-computed deep key than projecting the token's own exit-time hidden
state through each deeper layer's own key projection (ELLM/CALM-style)?

`donor_kv_experiment.py` runs one full forward pass of a causal LM (nothing
is actually skipped, so ground-truth deep K/V is available for every token),
then for each candidate exit layer and each token:

1. Picks a donor: the highest-scoring earlier token in a window `W`, scored
   by mean per-KV-head cosine similarity of **pre-RoPE** keys at the last
   layer both tokens would have computed.
2. Builds a **donor key fill**: takes the donor's key at each deeper layer,
   un-rotates it from the donor's position and re-rotates it to the exiting
   token's position (RoPE is an orthogonal per-frequency rotation, so this
   is exact — see design doc section 4.4).
3. Builds an **ELLM-style projected key fill**: `k_proj_l(input_layernorm_l(h_exit))`.
4. Builds the design's **own-state value fill**: `v_proj_l(input_layernorm_l(h_exit))`,
   and a **donor-value-copy** ablation baseline.
5. Scores all of the above against the true deep K/V.

Output: `donor_kv_results.json` with, per exit layer, the Spearman
correlation between check-layer similarity and deep borrowed-key similarity,
an eligibility/win-rate sweep over `tau_check`, and the value-fill
own-vs-donor comparison — matching the "required results" and "what to send
back for analysis" checklist in design doc section 7 (E0).

## Running it

```bash
pip install -r requirements.txt

# Offline dry run (no network, no model download): builds a small
# random-weight Llama-architecture model locally and validates the
# mechanism end-to-end. This is a plumbing check, NOT a feasibility result
# — see the "caveat" field it writes into donor_kv_results.json.
python donor_kv_experiment.py --demo

# Real feasibility run, once you have Hugging Face Hub access to the model:
python donor_kv_experiment.py \
    --model_name_or_path meta-llama/Meta-Llama-3-8B \
    --text "SELECT region, SUM(sales) FROM orders GROUP BY region"
```

`--model_name_or_path` accepts anything HF `AutoModelForCausalLM` can load
that mirrors the Llama decoder-layer layout (Llama, Qwen2, Mistral, and
similar — i.e. the models named in the design doc: Llama-3-8B, Qwen2.5-7B,
Mistral-7B, Llama-3.2-3B).

## Real-model result (first one)

A real-model run now exists: see
[`PHASE0_REAL_RESULTS.md`](PHASE0_REAL_RESULTS.md), with raw output in
`donor_kv_results.qwen05b.json` (SQL prompt) and
`donor_kv_results.qwen05b.general_text.json` (general-text prompt), both
against Qwen2.5-0.5B-Instruct. Short version: the own-state-value-vs-donor-
value split holds up perfectly (8/8), and donor-key borrowing clears the
design doc's go/no-go bar reliably only at the shallowest exit layer tested
(25% depth) — not an unconditional yes. Read the full writeup before citing
a number from this.

## Why the demo run isn't a real result

This sandbox has no network access to huggingface.co (org egress policy), so
`--demo` is the only mode that runs here. With **random, untrained** weights,
high-dimensional hidden states are nearly all mutually cosine-similar
(concentration of measure), so `eligible_fraction` and the borrow-vs-project
win rate saturate near 1.0 for basically any threshold — that's an artifact
of the untrained model, not evidence the donor-borrowing idea works. What the
demo run *does* prove:

- The RoPE forward/inverse math round-trips correctly (verified separately:
  `rope_apply(rope_inverse(k, pos), pos)` reproduces `k` to float32
  precision, and re-rotating to a different position matches rotating
  directly at that position).
- Donor selection, the key/value fill formulas, the Spearman/win-rate/
  eligibility metrics, and the JSON output shape all run end-to-end without
  errors.

Re-run with `--model_name_or_path` against a real checkpoint (outside this
sandbox, or once Hub access is enabled) to get an actual go/no-go signal
against the required results in design doc section 7 (E0):

- Spearman(check similarity, deep borrow similarity) ≥ ~0.5 at one or more
  exit layers.
- Borrowed keys beat projected keys for ≥60% of tokens above `tau_check`.
- ≥30% of tokens are borrow-eligible at that threshold.
- Own-state value projection beats donor-value copying (confirms the
  key/value split — values are not assumed to be locally similar the way
  keys are).

## Next steps (per design doc section 6)

- **Phase 1**: simulated early exit in HF — run real decoding with an exit
  policy, overwrite exited tokens' cache entries with the fills above, and
  measure end-to-end accuracy (SQL exact-match, perplexity) against
  baselines (no exit, ELLM projection, copy-state, mask).
- **Phase 2**: real early exit — a custom `Cache` subclass that actually
  stops computing layers for exited tokens and applies these fills, with
  wall-clock latency measurement.
- **Phase 3**: vLLM serving integration with unrotated-key, pointer-shared
  storage in the paged KV cache.
