"""Step 3 evaluation: every policy against full reasoning, and every adaptive policy against every fixed budget,
on the same queries (paired), with bootstrap CIs. Token and wall-clock costs per policy."""
from .compare import boot
from .metrics import ndcg_at_k


def policy_costs(state, traces):
    dec = sum(t["generated_tokens"] + t["peek_tokens"] + t["answer_tokens"] for t in traces)
    rt = [t["reasoning_tokens"] for t in traces if t["reasoning_tokens"] is not None]
    return {"windows": len(traces), "decode_tokens": dec,
            "peek_tokens": sum(t["peek_tokens"] for t in traces),
            "mean_reasoning_tokens": sum(rt) / max(len(rt), 1),
            "frac_stopped_early": sum(t["stopped_early"] for t in traces) / max(len(traces), 1),
            "frac_truncated": sum(t["truncated"] for t in traces) / max(len(traces), 1),
            "seconds": sum(state["window_seconds"]),
            "stop_at_tokens": _hist([t["reasoning_tokens"] for t in traces if t["stopped_early"]])}


def _hist(xs):
    h = {}
    for x in xs:
        h[str(x)] = h.get(str(x), 0) + 1
    return dict(sorted(h.items(), key=lambda kv: int(kv[0])))


def evaluate_domain(queries, bm25_runs, states, traces):
    """states/traces: {policy: state}, {policy: [trace records]} for the policies that finished all windows."""
    gold = {q["qid"]: q["gold"] for q in queries}
    qs = [q["qid"] for q in queries if all(q["qid"] in st["rankings"] for st in states.values())]
    nd = {p: [ndcg_at_k(st["rankings"][q], gold[q]) for q in qs] for p, st in states.items()}
    out = {"n_queries": len(qs), "ndcg_bm25": boot([ndcg_at_k(bm25_runs[q], gold[q]) for q in qs]), "policies": {}}
    full = states.get("full")
    fc = policy_costs(full, traces["full"]) if full is not None else None
    for p, st in states.items():
        r = {"ndcg": boot(nd[p]), **policy_costs(st, traces[p])}
        if full is not None and p != "full":
            r["ndcg_diff_vs_full"] = boot([x - y for x, y in zip(nd[p], nd["full"])])
            r["decode_tokens_saved_vs_full"] = 1 - r["decode_tokens"] / max(fc["decode_tokens"], 1)
            r["wallclock_saved_vs_full"] = 1 - r["seconds"] / max(fc["seconds"], 1e-9)
        out["policies"][p] = r
    fixed = [p for p in states if p.startswith("fixed")]
    for p in states:
        if p.startswith("adaptive"):
            out["policies"][p]["ndcg_diff_vs_fixed"] = {
                f: boot([x - y for x, y in zip(nd[p], nd[f])]) for f in fixed}
    return out
