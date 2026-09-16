# Donor-Based KV Hole Filling for Early-Exit LLM Inference

*Design document for implementation. Working title for paper and patent.*

Source: artifact `KPrgfwMaxSDMk1aWQUstTP`, imported for implementation tracking.

## 1. The idea in one paragraph

When a token exits early (stops after layer *e* of *L*), its KV entries for
layers *e+1..L* are never computed. Later tokens that go deeper need those
entries. Instead of recomputing them, copying the token's own shallow state
(ELLM/CALM style), or running a quantized copy of the model (River-LLM), we
**borrow the deep keys from a nearby "donor" token that ran full depth**, but
only after verifying that the two tokens' keys are similar at the last layer
both computed. Values are still computed cheaply from the exited token's own
hidden state, because values are not locally similar across tokens. If no
safe donor exists, fall back to exact recompute.

## 2. Why this is different from prior art

| Existing approach | How it fills the hole | Limitation |
| --- | --- | --- |
| Recompute (EE-LLM, DEED, AdaDecode) | Runs skipped layers later or in parallel | Little or no compute saving |
| Copy own state (CALM, ELLM, DYNAMAX) | Projects exit hidden state into deep K/V | Shallow state used as deep state, error accumulates |
| Mask (D-LLM) | Hides the token from deep attention | Information loss |
| Monotonic exit (SkipDecode) | Never creates holes | Inflexible |
| River-LLM | Runs a 4-bit copy of the skipped layers | Cost grows with skipped layers, cannot beat full quantization |
| **Donor borrowing (ours)** | **Real deep keys from a verified neighbor + own values** | Needs a donor nearby (solved by anchor tokens) |

Closest non-early-exit prior art: KVMerger (adjacent keys are highly
similar, used for compression), position-independent caching (RoPE
re-rotation). Neither handles entries that were never computed, and neither
verifies safety at a shared layer.

## 3. Worked example

Llama-3-8B (32 layers, 8 KV heads × 128 dims, fp16 ≈ 2 KB per K and per V,
per layer, per token).

Generating `SELECT region, SUM(sales)`:

1. `SUM` runs all 32 layers → eligible donor.
2. `(` exits after layer 10 → layers 11–32 are holes (22 layers).
3. Check: cosine similarity of `(` and `SUM` keys at layer 10 = 0.93 ≥
   threshold 0.85 → borrow allowed.
4. Keys for layers 11–32: pointer to `SUM`'s keys (≈44 KB not stored).
5. Values for layers 11–32: 22 value projections from `(`'s layer-10 hidden
   state.
6. `sales` runs full depth and attends to `(` normally. Attention sees the
   borrowed key re-positioned to `(`'s position.

Fill cost per hole (approx. operations): full recompute ~4.8B, ELLM ~185M,
**donor borrowing ~92M + tiny check**, with ~0 extra key memory.

## 4. Components

### 4.1 Exit map (per sequence)

One record per token:

```
ExitRecord {
  exit_layer: uint8        # L if full depth
  donor_idx:  int32        # -1 if none
  status:     enum {FULL, BORROWED, RECOMPUTED, REPAIRED}
  h_exit:     tensor|None  # saved exit hidden state (needed for value fill and repair)
}
```

`h_exit` costs `d_model × 2 bytes` (8 KB for Llama-3-8B). It can be dropped
after values are filled if repair is disabled.

### 4.2 Donor selection

- Candidates: earlier tokens within a window `W` (default 8) with
  `exit_layer == L` (or at least deeper than the hole layers needed).
- Skip attention-sink tokens (BOS and first few positions).
- Score: per-KV-head cosine similarity of **pre-RoPE keys** at the check
  layer `e` (last layer both computed), averaged over heads.
- Choose the highest-scoring candidate. Optional: top-2 weighted blend
  (dependent claim).

### 4.3 Safety check

```
borrow_ok = sim(K_e[t], K_e[d]) >= tau_check
```

`tau_check` is calibrated per model and per exit layer from the Phase 0
experiment (target: the threshold where borrowed keys beat projected keys
for most tokens).

### 4.4 Key fill (borrow)

For each hole layer `l > e`:

- **Target design (zero-copy):** cache stores keys **unrotated**; slot
  `(t, l)` holds a pointer to `(d, l)`. RoPE is applied inside attention
  using `t`'s position.
- **Prototype design (HF cache stores rotated keys):**

```
k_unrot = rope_inverse(K_cache[l][d], pos=d)
K_cache[l][t] = rope(k_unrot, pos=t)
```

(RoPE rotations are orthogonal, so inverse = rotate by −pos.)

### 4.5 Value fill (own state)

```
V_cache[l][t] = v_proj_l( input_layernorm_l( h_exit[t] ) )
```

### 4.6 Fallback

If `borrow_ok` is false: exact recompute (resume `h_exit` through layers
`e+1..L`), or ELLM-style projection for both K and V if latency budget is
tight. Make this a config flag.

### 4.7 Anchor tokens (guarantee donors exist)

Force full depth when either:

- `A` tokens have passed since the last full-depth token (default `A = 8`), or
- no candidate in the window passes `tau_check` for the token about to exit.

### 4.8 Donor-aware exit

The exit policy (confidence, router, whatever you already use) proposes exit
layer `e`. Final decision:

```
if confidence_ok(t, e) and exists_verified_donor(t, e):
    exit at e
else:
    continue deeper (or become an anchor)
```

### 4.9 Attention-triggered repair (optional)

At deep layer `l`, if a later query puts attention weight `> tau_repair` on a
BORROWED slot, schedule exact recompute of that token's deep KV (from
`h_exit`) and mark it REPAIRED. Protects accuracy on important tokens.

## 5. Decode step pseudocode

```python
def decode_step(t, x):
    h = embed(x)
    for l in range(L):
        h = layer[l](h, kv_cache=cache, layer=l)   # writes real K/V for t at l
        if l + 1 < L and wants_exit(h, l + 1):
            e = l + 1
            d = select_donor(t, check_layer=l, window=W)
            if d is not None and since_last_anchor(t) < A:
                exit_map[t] = ExitRecord(e, d, BORROWED, h)
                for hl in range(e, L):
                    cache.set_key(hl, t, borrow_key(hl, d, t))
                    cache.set_value(hl, t, own_value(hl, h))
                return lm_head(norm(h))
            # else: no safe donor -> keep going (token becomes a donor)
    exit_map[t] = ExitRecord(L, -1, FULL, None)
    return lm_head(norm(h))
```

Layer indexing note: `e` = number of layers computed. Hole layers are
0-indexed `e..L-1`. The check uses 0-indexed layer `e-1`.

## 6. Implementation plan

**Phase 0: offline feasibility** ([`experiments/donor_kv_experiment.py`](../experiments/donor_kv_experiment.py))

- Full forward pass, compare borrowed vs projected keys/values against true
  deep K/V.
- Go/no-go: Spearman(check sim, deep borrow sim) > ~0.5, and borrowed keys
  beat projection for most tokens above `tau_check`.

**Phase 1: simulated early exit in HuggingFace**

- Run full decoding, but after each step overwrite the cache entries of
  "exited" tokens (chosen by your exit policy) with borrowed keys +
  projected values.
- Measure: SQL exact-match / execution accuracy on bqpoc or Spider,
  perplexity, fraction of tokens exited.
- Baselines: no exit, ELLM projection, copy-state, mask.

**Phase 2: real early exit in HF**

- Custom `Cache` subclass holding the exit map, donor pointers, and fill
  logic.
- Measure wall-clock latency and tokens/sec (batch size 1 first).

**Phase 3: serving integration (vLLM)**

- Store unrotated keys; donor slot = block-table pointer (zero-copy).
- Attention backend applies RoPE per request position.
- Measure: memory per token, throughput at batch > 1, p99 latency. Compare
  with DREX and River-LLM where possible.

**Phase 4: embodiments**

- On-device (Galaxy NPU, DRAM-bound).
- Device–cloud split: cloud fills holes of device-exited tokens from
  cloud-side donors, reducing hidden-state upload and recompute.
- Partition escalation (small nested model → full model).

## 7. Experiments and required results

Common setup for all experiments:

- **Models:** Llama-3-8B (main), plus at least two of Qwen2.5-7B,
  Mistral-7B, Llama-3.2-3B (shows it generalizes).
- **Workloads:** SQL generation (bqpoc benchmark, Spider or BIRD), general
  text (WikiText-2 perplexity), reasoning (GSM8K). SQL is the headline, the
  others show it is not SQL-specific.
- **Exit layers tested:** roughly 25%, 40%, 50%, 60% of depth (8, 12, 16, 20
  for 32 layers).
- **Baselines:** full model (no exit), ELLM projection (own K and V),
  CALM-style copy, D-LLM-style mask, exact recompute. River-LLM where code
  is available.

### E0. Feasibility: are neighbor keys a good substitute? (offline, script ready)

- **What:** compare borrowed keys vs projected keys against the true deep
  keys; same for values.
- **Required result:**
  - Spearman(check similarity, deep borrow similarity) ≥ ~0.5 at one or more
    exit layers.
  - Above a threshold `tau_check`, borrowed keys beat projected keys for
    ≥ 60% of tokens.
  - At least ~30% of tokens are borrow-eligible at that threshold.
  - Values: projection ≥ borrowing (confirms the key/value split).
- **If it fails:** try larger window `W`, later exit layers, or multi-donor
  blend before stopping.
- **Used for:** go/no-go, core patent claim (the check predicts safety),
  paper motivation figure.

### E1. Attention fidelity: does the fill change what later tokens see?

- **What:** for real later query tokens, compute attention in each hole
  layer with (a) true KV, (b) donor fill, (c) ELLM fill, (d) copy, (e) mask.
  Report KL divergence of attention weights and relative error of the
  attention output.
- **Required result:** donor fill has lower attention-output error than
  ELLM and copy at the same exit rate.
- **Used for:** mechanism evidence; explains why accuracy holds.

### E2. End-to-end accuracy (simulated exit in HF)

- **What:** normal decoding with your exit policy; after each step,
  overwrite exited tokens' deep KV using each fill method. Sweep exit rate
  (e.g., 20%, 30%, 40%, 50% of tokens).
- **Required result:**
  - ≤ 1 point drop in SQL execution accuracy vs full model at ≥ 30% exit
    rate.
  - Better accuracy than ELLM, copy, and mask at every matched exit rate (an
    accuracy-vs-exit-rate curve).
- **Used for:** the main paper table; technical-effect evidence for the
  patent.

### E3. Ablations (the non-obviousness evidence)

- **Donor choice:** best-similarity donor vs nearest previous token vs
  **random donor in window**. Random must be clearly worse; this proves the
  check matters and is not a trivial copy.
- **Check on/off:** borrow always vs borrow only when `sim ≥ tau_check`.
- **Threshold sweep:** `tau_check` from 0.6 to 0.95 (accuracy vs eligible
  fraction).
- **Window `W`:** 1, 4, 8, 16, 32.
- **Anchor interval `A`:** off, 4, 8, 16.
- **Keys-only vs keys+values borrowing:** keys+values should be worse.
- **Repair on/off:** accuracy gain vs repair rate.
- **Required result:** each mechanism in the claims shows a measurable
  contribution.

### E4. Latency and memory (real exit in HF, batch size 1)

- **What:** custom cache with real early exit and donor fill.
- **Metrics:** tokens/sec, time per output token, fill overhead (ms per
  hole), check overhead, KV bytes per token.
- **Required result:**
  - Faster than ELLM at equal or better accuracy.
  - Hole key memory ≈ 0 with pointer sharing (≈ 50% less hole memory than
    ELLM).
  - Check overhead < 5% of step time.
- **Used for:** patent technical effect (compute + memory), paper
  efficiency table.

### E5. Serving system (vLLM, batch > 1)

- **What:** unrotated keys + pointer-based sharing in paged KV; mixed-exit
  batches.
- **Metrics:** throughput, p50/p99 latency, max concurrent users per GPU,
  memory per request.
- **Required result:** higher throughput and more users per GPU than
  no-exit serving and ELLM-style exit at matched accuracy; compare with
  DREX / River-LLM numbers where possible.
- **Used for:** SIGMOD systems contribution.

### E6. Embodiments

- **On-device:** run on a phone-class device or emulate a DRAM cap; report
  longest context that fits and tokens/sec.
- **Device–cloud split:** measure bytes uploaded and cloud recompute with
  donor fill vs uploading hidden states (CE-CoLLM style).
- **Partition escalation:** accuracy and recompute saved when switching from
  a small partition to the full model mid-generation.
- **Required result:** a clear saving in at least the on-device case
  (Samsung hardware anchor).

### E7. Detectability evidence (for the patent)

- **What:** plot KV memory growth per generated token and show periodic
  full-depth (anchor) tokens.
- **Required result:** memory grows measurably slower than
  `layers × per-layer KV size`, a pattern an outside party could observe.

### Priority

- **Patent filing:** E0, E2, E3 (especially random-donor ablation), E4
  memory numbers.
- **SIGMOD paper:** all of the above, with E4 and E5 as the core systems
  results.

### What to send back for analysis

- JSON output of E0 (`donor_kv_results.json`) per model and workload.
- For E2 and E3: a table of accuracy vs exit rate per fill method, plus the
  exit policy and thresholds used.
- For E4 and E5: hardware, batch size, and raw latency/memory logs.
- Any failure cases (examples where borrowing hurt), which are useful for
  designing the repair rule.

## 8. Patent claim map

**Independent claim (sketch):** on early exit of a token at layer *e*,
select a donor token that computed deeper layers; compare their keys at a
layer both computed; if similarity meets a threshold, serve the exited
token's deeper-layer keys from the donor's keys, and compute its
deeper-layer values from its own exit hidden state; otherwise recompute.

**Dependent claims:**

1. Unrotated key storage with pointer-based (zero-copy) sharing in a paged
   KV cache.
2. Anchor-token scheduling to guarantee donor availability.
3. Donor-aware exit decision.
4. Attention-triggered repair of borrowed entries.
5. Multi-donor weighted blend.
6. On-device NPU embodiment with memory-bounded KV.
7. Device–cloud split embodiment.
8. Nested/partitioned model escalation embodiment.

**Detectability angles:** KV memory growth below `layers × per-layer size`
per token; periodic full-depth tokens; pointer-shared KV blocks.

## 9. Risks and open questions

- Deep-layer key similarity between neighbors may be weaker than at the
  layers KVMerger measured. Phase 0 answers this.
- Must beat ELLM on accuracy at similar cost, not only on speed.
- Obviousness challenge (KVMerger + ELLM + position-independent caching).
  Defense: verification at the shared layer, anchor tokens, donor-aware
  exit, and experimental evidence.
- Models with key normalization after projection (e.g., Qwen3) need the
  check and borrow applied after `k_norm`.
- Batch > 1 with mixed exits: combine with depth-aware batching (see DREX)
  in Phase 3.
- A formal patent search by the IP team is still required before filing.
