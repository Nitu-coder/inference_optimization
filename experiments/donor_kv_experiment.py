#!/usr/bin/env python3
"""
Phase 0 feasibility experiment for "Donor-Based KV Hole Filling for Early-Exit
LLM Inference" (see /docs/donor_kv_design.md, section 7, experiment E0).

Question: if a token exits early at layer e, is a nearby "donor" token's key
at deeper layers (l > e-1) a better substitute for the token's true (never
computed) deep key than the usual "project the token's own exit hidden state
through each deeper layer's own projection" baseline (ELLM/CALM-style)?

This script runs a full forward pass of a causal LM (nothing is actually
skipped), so every token's true deep K/V is known. For each candidate exit
layer and each token, it then simulates the hole-filling methods and scores
them against ground truth:

  - donor key fill   : borrow the best-scoring earlier token's key at each
                        deeper layer, re-rotated (RoPE) to the token's own
                        position (design doc section 4.4, "prototype design").
  - projected key fill (ELLM baseline): k_proj_l(input_layernorm_l(h_exit)).
  - own-state value fill (this design): v_proj_l(input_layernorm_l(h_exit)).
  - donor value fill (ablation): copy the donor's value outright.

Required go/no-go result (design doc, E0):
  - Spearman(check-layer similarity, deep borrowed-key similarity) >= ~0.5
    at one or more exit layers.
  - Above some tau_check, borrowed keys beat projected keys for >=60% of
    eligible tokens.
  - >=30% of tokens are borrow-eligible at that threshold.
  - Values: own-state projection beats donor-value copying (confirms the
    key/value split in the design).

Usage:
  # Real pretrained model (needs network access to the HF Hub):
  python donor_kv_experiment.py --model_name_or_path meta-llama/Meta-Llama-3-8B \
      --text "SELECT region, SUM(sales) FROM orders GROUP BY region"

  # Offline dry run against a small, locally constructed, randomly
  # initialized Llama-architecture model (no downloads, no network):
  python donor_kv_experiment.py --demo
"""
import argparse
import json
import random
import sys
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

try:
    from scipy.stats import spearmanr
except ImportError:  # pragma: no cover
    spearmanr = None


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------

def build_demo_model(seed: int, vocab_size: int, hidden_size: int,
                      num_layers: int, num_heads: int, num_kv_heads: int,
                      head_dim: int, seq_len: int):
    """Construct a small Llama-architecture model with random weights.

    Used when no --model_name_or_path is given (or when the environment has
    no network access to the Hugging Face Hub). The point of Phase 0 is to
    validate the *mechanism* (RoPE re-rotation, donor selection, the
    key/value fill formulas, the metrics) end-to-end; swap in a real
    checkpoint via --model_name_or_path for numbers that mean something
    about actual model behavior.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=max(seq_len * 2, 128),
        head_dim=head_dim,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model, config


def load_pretrained_model(model_name_or_path: str):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype=torch.float32
    )
    model.eval()
    return model, config


def get_decoder_layers(model):
    """Works for Llama, Qwen2, Mistral, and other models that mirror the
    LlamaDecoderLayer module layout (self_attn.{q,k,v,o}_proj,
    input_layernorm)."""
    return model.model.layers


def get_rotary_module(model):
    return model.model.rotary_emb


# --------------------------------------------------------------------------
# RoPE math (HF "rotate_half" convention: q_embed = q*cos + rotate_half(q)*sin)
# RoPE is an orthogonal (per-frequency 2D rotation) transform, so rotating by
# -pos inverts it: x = embed*cos - rotate_half(embed)*sin.
# See design doc section 4.4.
# --------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def get_cos_sin(rotary_module, position: int, head_dim: int, dtype, device):
    dummy = torch.zeros(1, 1, head_dim, dtype=dtype, device=device)
    position_ids = torch.tensor([[position]], device=device)
    cos, sin = rotary_module(dummy, position_ids)
    return cos.squeeze(0).squeeze(0), sin.squeeze(0).squeeze(0)  # [head_dim]


def rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


def rope_inverse(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos - rotate_half(x) * sin


# --------------------------------------------------------------------------
# Similarity helpers
# --------------------------------------------------------------------------

def per_head_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """a, b: [num_kv_heads, head_dim] -> mean cosine similarity over heads."""
    sims = F.cosine_similarity(a, b, dim=-1)
    return sims.mean().item()


# --------------------------------------------------------------------------
# Core experiment
# --------------------------------------------------------------------------

@dataclass
class TokenRecord:
    t: int
    exit_layer: int
    donor: int
    check_sim: float
    deep_borrow_key_sim: float
    deep_proj_key_sim: float
    deep_own_value_sim: float
    deep_donor_value_sim: float
    random_donor: int = None
    deep_random_key_sim: float = None


@dataclass
class ExitLayerResult:
    exit_layer: int
    num_tokens: int
    records: list = field(default_factory=list)
    spearman_check_vs_borrow: float = None
    tau_sweep: dict = field(default_factory=dict)


def select_donor(check_keys_prerope, t, window, num_sinks):
    """check_keys_prerope: dict token_idx -> [num_kv_heads, head_dim] tensor
    of pre-RoPE keys at the check layer. Returns (donor_idx, score) or
    (None, 0.0) if no candidate is available."""
    lo = max(num_sinks, t - window)
    best_d, best_score = None, -1.0
    for d in range(lo, t):
        score = per_head_cosine(check_keys_prerope[t], check_keys_prerope[d])
        if score > best_score:
            best_d, best_score = d, score
    return best_d, best_score


def run_experiment(model, config, input_ids, exit_layer_fracs, window,
                    num_sinks, tau_values, random_seed=0):
    device = input_ids.device
    dtype = next(model.parameters()).dtype
    seq_len = input_ids.shape[1]

    num_layers = config.num_hidden_layers
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    num_kv_heads = config.num_key_value_heads or config.num_attention_heads

    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=True)

    hidden_states = out.hidden_states  # len = num_layers + 1
    cache = out.past_key_values        # cache.layers[l].keys/.values, post-RoPE keys
    layers = get_decoder_layers(model)
    rotary = get_rotary_module(model)

    # Pre-RoPE keys per layer per position, computed lazily and cached.
    prerope_cache = {}

    def prerope_key(layer_idx, pos):
        key = (layer_idx, pos)
        if key not in prerope_cache:
            k = cache.layers[layer_idx].keys[0, :, pos, :]  # [num_kv_heads, head_dim]
            cos, sin = get_cos_sin(rotary, pos, head_dim, dtype, device)
            prerope_cache[key] = rope_inverse(k, cos, sin)
        return prerope_cache[key]

    def cached_key(layer_idx, pos):
        return cache.layers[layer_idx].keys[0, :, pos, :]

    def cached_value(layer_idx, pos):
        return cache.layers[layer_idx].values[0, :, pos, :]

    def projected_key(layer_idx, t, h_exit):
        layer = layers[layer_idx]
        normed = layer.input_layernorm(h_exit)
        proj = layer.self_attn.k_proj(normed)
        return proj.view(num_kv_heads, head_dim)

    def projected_value(layer_idx, t, h_exit):
        layer = layers[layer_idx]
        normed = layer.input_layernorm(h_exit)
        proj = layer.self_attn.v_proj(normed)
        return proj.view(num_kv_heads, head_dim)

    rng = random.Random(random_seed)

    results = []
    for frac in exit_layer_fracs:
        e = max(1, min(num_layers - 1, round(frac * num_layers)))
        check_layer = e - 1

        # pre-RoPE keys at the check layer for every candidate position
        check_prerope = {pos: prerope_key(check_layer, pos) for pos in range(seq_len)}

        records = []
        for t in range(num_sinks + 1, seq_len):
            donor, check_sim = select_donor(check_prerope, t, window, num_sinks)
            if donor is None:
                continue

            candidates = [d for d in range(max(num_sinks, t - window), t)]
            random_donor = rng.choice(candidates) if candidates else None

            h_exit = hidden_states[e][0, t, :]  # input to layer e == exit-time state
            cos_t, sin_t = get_cos_sin(rotary, t, head_dim, dtype, device)
            cos_d, sin_d = get_cos_sin(rotary, donor, head_dim, dtype, device)
            if random_donor is not None and random_donor != donor:
                cos_r, sin_r = get_cos_sin(rotary, random_donor, head_dim, dtype, device)

            borrow_key_sims, proj_key_sims, random_key_sims = [], [], []
            own_val_sims, donor_val_sims = [], []
            for l in range(e, num_layers):
                true_key = cached_key(l, t)
                true_val = cached_value(l, t)

                k_donor_raw = cached_key(l, donor)
                k_unrot = rope_inverse(k_donor_raw, cos_d, sin_d)
                borrowed_key = rope_apply(k_unrot, cos_t, sin_t)
                borrow_key_sims.append(per_head_cosine(borrowed_key, true_key))

                if random_donor is not None:
                    if random_donor == donor:
                        random_key_sims.append(borrow_key_sims[-1])
                    else:
                        k_rand_raw = cached_key(l, random_donor)
                        k_rand_unrot = rope_inverse(k_rand_raw, cos_r, sin_r)
                        random_key = rope_apply(k_rand_unrot, cos_t, sin_t)
                        random_key_sims.append(per_head_cosine(random_key, true_key))

                proj_key = projected_key(l, t, h_exit)
                proj_key_sims.append(per_head_cosine(proj_key, true_key))

                own_val = projected_value(l, t, h_exit)
                own_val_sims.append(per_head_cosine(own_val, true_val))

                donor_val = cached_value(l, donor)
                donor_val_sims.append(per_head_cosine(donor_val, true_val))

            records.append(TokenRecord(
                t=t, exit_layer=e, donor=donor, check_sim=check_sim,
                deep_borrow_key_sim=sum(borrow_key_sims) / len(borrow_key_sims),
                deep_proj_key_sim=sum(proj_key_sims) / len(proj_key_sims),
                deep_own_value_sim=sum(own_val_sims) / len(own_val_sims),
                deep_donor_value_sim=sum(donor_val_sims) / len(donor_val_sims),
                random_donor=random_donor,
                deep_random_key_sim=(sum(random_key_sims) / len(random_key_sims)) if random_key_sims else None,
            ))

        result = ExitLayerResult(exit_layer=e, num_tokens=len(records), records=records)

        if len(records) >= 3 and spearmanr is not None:
            checks = [r.check_sim for r in records]
            borrows = [r.deep_borrow_key_sim for r in records]
            rho, _ = spearmanr(checks, borrows)
            result.spearman_check_vs_borrow = float(rho)

        for tau in tau_values:
            eligible = [r for r in records if r.check_sim >= tau]
            eligible_frac = len(eligible) / len(records) if records else 0.0
            if eligible:
                wins = sum(1 for r in eligible if r.deep_borrow_key_sim > r.deep_proj_key_sim)
                win_rate = wins / len(eligible)
            else:
                win_rate = None
            result.tau_sweep[tau] = {
                "eligible_fraction": eligible_frac,
                "borrow_beats_projection_win_rate": win_rate,
            }

        results.append(result)

    return results


def summarize(results, tau_values):
    summary = {"exit_layers": []}
    any_pass = False
    for r in results:
        own_vals = [rec.deep_own_value_sim for rec in r.records]
        donor_vals = [rec.deep_donor_value_sim for rec in r.records]
        mean_own = sum(own_vals) / len(own_vals) if own_vals else None
        mean_donor = sum(donor_vals) / len(donor_vals) if donor_vals else None

        best_tau_pass = None
        for tau in tau_values:
            stats = r.tau_sweep[tau]
            wr = stats["borrow_beats_projection_win_rate"]
            ef = stats["eligible_fraction"]
            passes = (
                r.spearman_check_vs_borrow is not None
                and r.spearman_check_vs_borrow >= 0.5
                and wr is not None and wr >= 0.6
                and ef >= 0.3
            )
            if passes:
                any_pass = True
                if best_tau_pass is None:
                    best_tau_pass = tau

        entry = {
            "exit_layer": r.exit_layer,
            "num_tokens": r.num_tokens,
            "spearman_check_vs_deep_borrow_sim": r.spearman_check_vs_borrow,
            "mean_own_state_value_sim": mean_own,
            "mean_donor_copy_value_sim": mean_donor,
            "value_split_confirmed": (
                mean_own is not None and mean_donor is not None and mean_own > mean_donor
            ),
            "tau_sweep": {str(k): v for k, v in r.tau_sweep.items()},
            "first_passing_tau": best_tau_pass,
        }
        summary["exit_layers"].append(entry)

    summary["go_no_go"] = "GO" if any_pass else "NO-GO"
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name_or_path", type=str, default=None,
                    help="HF hub id or local path of a Llama-family causal LM. "
                         "Omit (or pass --demo) to use a small local random-weight model.")
    p.add_argument("--demo", action="store_true",
                    help="Force the offline synthetic demo model even if "
                         "--model_name_or_path is set.")
    p.add_argument("--text", type=str, default=None,
                    help="Prompt to tokenize and run (needs a tokenizer, i.e. "
                         "--model_name_or_path with network/cache access). "
                         "Ignored in demo mode.")
    p.add_argument("--seq_len", type=int, default=64,
                    help="Sequence length for the demo model's random input.")
    p.add_argument("--vocab_size", type=int, default=1000)
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=32)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--head_dim", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=int, default=8, help="Donor search window W.")
    p.add_argument("--num_sinks", type=int, default=4, help="Attention-sink positions skipped as donors.")
    p.add_argument("--exit_fracs", type=float, nargs="+", default=[0.25, 0.40, 0.50, 0.60])
    p.add_argument("--tau_values", type=float, nargs="+",
                    default=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    p.add_argument("--output", type=str, default="donor_kv_results.json")
    args = p.parse_args()

    use_demo = args.demo or args.model_name_or_path is None

    if use_demo:
        print("[donor_kv_experiment] No real model requested (or --demo set): "
              "building a small local random-weight Llama-architecture model. "
              "This validates the mechanism, not real-model numbers. Pass "
              "--model_name_or_path <hf-id-or-local-path> for a real feasibility run.",
              file=sys.stderr)
        model, config = build_demo_model(
            seed=args.seed, vocab_size=args.vocab_size, hidden_size=args.hidden_size,
            num_layers=args.num_layers, num_heads=args.num_heads,
            num_kv_heads=args.num_kv_heads, head_dim=args.head_dim, seq_len=args.seq_len,
        )
        torch.manual_seed(args.seed)
        input_ids = torch.randint(0, args.vocab_size, (1, args.seq_len))
        model_id = f"demo-llama-L{args.num_layers}-H{args.hidden_size}"
    else:
        model, config = load_pretrained_model(args.model_name_or_path)
        if args.text is None:
            raise SystemExit("--text is required when --model_name_or_path is given")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
        input_ids = tok(args.text, return_tensors="pt").input_ids
        model_id = args.model_name_or_path

    results = run_experiment(
        model, config, input_ids,
        exit_layer_fracs=args.exit_fracs, window=args.window,
        num_sinks=args.num_sinks, tau_values=args.tau_values,
    )
    summary = summarize(results, args.tau_values)
    summary["model"] = model_id
    summary["seq_len"] = int(input_ids.shape[1])
    summary["window"] = args.window
    summary["num_sinks"] = args.num_sinks
    summary["mode"] = "demo (random weights)" if use_demo else "pretrained"
    if use_demo:
        summary["caveat"] = (
            "Random, untrained weights. High-dimensional random-init hidden "
            "states are nearly all mutually cosine-similar (concentration of "
            "measure), so eligible_fraction/win_rate saturate near 1.0 here "
            "regardless of the donor mechanism's real quality. This run only "
            "validates that the RoPE re-rotation, donor selection, and fill "
            "formulas are wired correctly end-to-end -- it is NOT a Phase 0 "
            "feasibility result. Re-run with --model_name_or_path pointing "
            "at a real checkpoint (Llama-3-8B, Qwen2.5-7B, Mistral-7B, "
            "Llama-3.2-3B) for a result that means anything about go/no-go."
        )

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\n[donor_kv_experiment] wrote {args.output}", file=sys.stderr)
    print(f"[donor_kv_experiment] go/no-go: {summary['go_no_go']}", file=sys.stderr)


if __name__ == "__main__":
    main()
