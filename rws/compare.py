"""Step 2 evaluation: early exit vs full reasoning on the same queries (paired), with bootstrap CIs."""
import json, random
from .metrics import ndcg_at_k


def boot(xs, n=4000, seed=0):
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [sum(xs) / len(xs), ms[int(.025 * n)], ms[int(.975 * n)]]


def compare(queries, bm25_runs, full_state, full_traces, ee_state, ee_traces):
    gold = {q["qid"]: q["gold"] for q in queries}
    qs = [q for q in full_state["rankings"] if q in ee_state["rankings"]]
    nd = lambda r, q: ndcg_at_k(r, gold[q])
    full = [nd(full_state["rankings"][q], q) for q in qs]
    ee = [nd(ee_state["rankings"][q], q) for q in qs]
    bm = [nd(bm25_runs[q], q) for q in qs]
    full_dec = sum(len(t["out_ids"]) for t in full_traces)
    ee_dec = sum(t["generated_tokens"] + t["peek_tokens"] + t["answer_tokens"] for t in ee_traces)
    return {
        "n_queries": len(qs), "n_windows": len(ee_traces),
        "ndcg_bm25": boot(bm), "ndcg_full": boot(full), "ndcg_early_exit": boot(ee),
        "ndcg_diff_ee_minus_full": boot([e - f for e, f in zip(ee, full)]),
        "frac_windows_stopped_early": sum(t["stopped_early"] for t in ee_traces) / max(len(ee_traces), 1),
        "decode_tokens_full": full_dec, "decode_tokens_early_exit": ee_dec,
        "decode_tokens_saved": 1 - ee_dec / max(full_dec, 1),
        "peek_tokens_share_of_ee": sum(t["peek_tokens"] for t in ee_traces) / max(ee_dec, 1),
        "seconds_full": sum(full_state.get("round_seconds", [])) or full_state.get("gen_seconds"),
        "seconds_early_exit": sum(ee_state["round_seconds"]),
        "wallclock_saved": 1 - sum(ee_state["round_seconds"]) / max(sum(full_state.get("round_seconds", [])) or full_state.get("gen_seconds", 1), 1e-9),
        "per_window_stop_rate": [sum(t["stopped_early"] for t in ee_traces if t["win"] == w) /
                                 max(sum(1 for t in ee_traces if t["win"] == w), 1)
                                 for w in sorted({t["win"] for t in ee_traces})],
    }
