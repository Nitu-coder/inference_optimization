#!/usr/bin/env python3
"""Batch Phase 0 (E0) run across many sequences and two real models, plus
the random-donor ablation from design doc section E3 ("Donor choice: best-
similarity donor vs random donor in window. Random must be clearly worse;
this proves the check matters and is not a trivial copy.").

Models are loaded from local GGUF files (see experiments/README.md for
provenance) rather than --model_name_or_path, since this is a one-off batch
driver, not the CLI tool.
"""
import json
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from donor_kv_experiment import run_experiment  # noqa: E402

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None

SQL_PROMPTS = [
    "SELECT region, SUM(sales) FROM orders GROUP BY region ORDER BY SUM(sales) DESC LIMIT 10;",
    "SELECT customer_id, COUNT(*) AS num_orders FROM orders WHERE status = 'shipped' GROUP BY customer_id HAVING COUNT(*) > 5;",
    "SELECT p.name, c.category_name FROM products p JOIN categories c ON p.category_id = c.id WHERE p.price > 100;",
    "UPDATE employees SET salary = salary * 1.05 WHERE department = 'engineering' AND tenure_years >= 3;",
    "SELECT DATE_TRUNC('month', created_at) AS month, AVG(amount) FROM transactions GROUP BY month ORDER BY month;",
    "SELECT user_id FROM sessions WHERE login_time BETWEEN '2024-01-01' AND '2024-02-01' AND country = 'US';",
    "DELETE FROM inventory WHERE quantity = 0 AND last_restock_date < NOW() - INTERVAL '90 days';",
    "SELECT a.author_name, COUNT(b.id) AS num_books FROM authors a LEFT JOIN books b ON a.id = b.author_id GROUP BY a.author_name;",
    "SELECT AVG(response_time_ms) FROM api_logs WHERE endpoint = '/checkout' AND status_code = 200;",
    "CREATE TABLE audit_log (id SERIAL PRIMARY KEY, action VARCHAR(50), user_id INT, created_at TIMESTAMP DEFAULT NOW());",
]

GENERAL_PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains.",
    "Climate change is reshaping coastlines around the world, forcing entire communities to reconsider where and how they build.",
    "She opened the old wooden box and found a stack of letters tied together with a faded red ribbon.",
    "The committee debated for hours before finally agreeing on a compromise that satisfied neither side completely.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside the chloroplasts of plant cells.",
    "After the long hike up the ridge, they paused to watch the clouds roll in over the valley below.",
    "The startup's founders spent their first year iterating on a product nobody wanted before finally finding a market fit.",
    "In ancient Rome, aqueducts carried fresh water for many miles using nothing but gravity and precise engineering.",
    "The orchestra fell silent for a moment before the conductor raised his baton for the final movement.",
    "Economists disagree about whether the policy will reduce inflation or simply shift its burden onto future generations.",
]

MODELS = [
    {
        "name": "Qwen2.5-0.5B-Instruct-Q5_K_M",
        "path": "/home/user/models_cache",
        "gguf_file": "qwen2.5-0.5b-instruct-q5_k_m.gguf",
    },
    {
        "name": "Qwen2.5-1.5B-Instruct-Q4_K_M",
        "path": "/home/user/models_cache",
        "gguf_file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
]

EXIT_FRACS = [0.25, 0.40, 0.50, 0.60]
TAU_VALUES = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
WINDOW = 8
NUM_SINKS = 2


def run_one_model(model_spec):
    print(f"\n=== Loading {model_spec['name']} ===", file=sys.stderr)
    config = AutoConfig.from_pretrained(model_spec["path"], gguf_file=model_spec["gguf_file"])
    model = AutoModelForCausalLM.from_pretrained(
        model_spec["path"], gguf_file=model_spec["gguf_file"], dtype=torch.float32
    )
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_spec["path"], gguf_file=model_spec["gguf_file"])

    all_records_by_exit_layer = {}  # exit_layer -> list of TokenRecord across all sequences

    for workload, prompts in (("sql", SQL_PROMPTS), ("general_text", GENERAL_PROMPTS)):
        for i, text in enumerate(prompts):
            input_ids = tok(text, return_tensors="pt").input_ids
            if input_ids.shape[1] < NUM_SINKS + 3:
                continue
            results = run_experiment(
                model, config, input_ids,
                exit_layer_fracs=EXIT_FRACS, window=WINDOW, num_sinks=NUM_SINKS,
                tau_values=TAU_VALUES, random_seed=hash((workload, i)) & 0xFFFF,
            )
            for r in results:
                all_records_by_exit_layer.setdefault(r.exit_layer, []).extend(
                    [(workload, i, rec) for rec in r.records]
                )
            print(f"  [{model_spec['name']}] {workload} #{i}: seq_len={input_ids.shape[1]}", file=sys.stderr)

    return all_records_by_exit_layer


def aggregate(all_records_by_exit_layer, tau_values):
    out = {}
    for exit_layer, triples in sorted(all_records_by_exit_layer.items()):
        recs = [rec for (_, _, rec) in triples]
        n = len(recs)
        checks = [r.check_sim for r in recs]
        borrows = [r.deep_borrow_key_sim for r in recs]
        rho = None
        if n >= 3 and spearmanr is not None:
            rho, _ = spearmanr(checks, borrows)
            rho = float(rho)

        mean_own_val = sum(r.deep_own_value_sim for r in recs) / n
        mean_donor_val = sum(r.deep_donor_value_sim for r in recs) / n

        random_recs = [r for r in recs if r.deep_random_key_sim is not None]
        mean_best = sum(r.deep_borrow_key_sim for r in random_recs) / len(random_recs) if random_recs else None
        mean_random = sum(r.deep_random_key_sim for r in random_recs) / len(random_recs) if random_recs else None
        best_beats_random_rate = (
            sum(1 for r in random_recs if r.deep_borrow_key_sim > r.deep_random_key_sim) / len(random_recs)
            if random_recs else None
        )

        tau_sweep = {}
        for tau in tau_values:
            eligible = [r for r in recs if r.check_sim >= tau]
            eligible_frac = len(eligible) / n if n else 0.0
            win_rate = (
                sum(1 for r in eligible if r.deep_borrow_key_sim > r.deep_proj_key_sim) / len(eligible)
                if eligible else None
            )
            tau_sweep[str(tau)] = {
                "eligible_fraction": eligible_frac,
                "borrow_beats_projection_win_rate": win_rate,
                "n_eligible": len(eligible),
            }

        first_passing_tau = None
        for tau in tau_values:
            s = tau_sweep[str(tau)]
            if (
                rho is not None and rho >= 0.5
                and s["borrow_beats_projection_win_rate"] is not None
                and s["borrow_beats_projection_win_rate"] >= 0.6
                and s["eligible_fraction"] >= 0.3
            ):
                first_passing_tau = tau
                break

        out[str(exit_layer)] = {
            "exit_layer": exit_layer,
            "num_tokens": n,
            "spearman_check_vs_deep_borrow_sim": rho,
            "mean_own_state_value_sim": mean_own_val,
            "mean_donor_copy_value_sim": mean_donor_val,
            "value_split_confirmed": mean_own_val > mean_donor_val,
            "mean_best_donor_key_sim": mean_best,
            "mean_random_donor_key_sim": mean_random,
            "best_donor_beats_random_donor_rate": best_beats_random_rate,
            "tau_sweep": tau_sweep,
            "first_passing_tau": first_passing_tau,
        }
    return out


def main():
    full = {}
    for model_spec in MODELS:
        records = run_one_model(model_spec)
        full[model_spec["name"]] = {
            "num_sequences": len(SQL_PROMPTS) + len(GENERAL_PROMPTS),
            "window": WINDOW,
            "num_sinks": NUM_SINKS,
            "by_exit_layer": aggregate(records, TAU_VALUES),
        }

    with open("donor_kv_results.batch.json", "w") as f:
        json.dump(full, f, indent=2)

    for model_name, data in full.items():
        print(f"\n=== {model_name} (pooled over {data['num_sequences']} sequences) ===")
        for el, stats in data["by_exit_layer"].items():
            print(
                f"  exit_layer={el:>3} n={stats['num_tokens']:>3} "
                f"spearman={stats['spearman_check_vs_deep_borrow_sim']} "
                f"value_split={stats['value_split_confirmed']} "
                f"best_vs_random_win_rate={stats['best_donor_beats_random_donor_rate']} "
                f"first_passing_tau={stats['first_passing_tau']}"
            )

    print("\nWrote donor_kv_results.batch.json", file=sys.stderr)


if __name__ == "__main__":
    main()
