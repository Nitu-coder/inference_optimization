"""Stage C: offline analysis of probes -> answers RQ1 ("when does the ranking settle?") and gives the go/no-go."""
import statistics as st
from .metrics import ndcg_at_k, rbo


def head(perm, c):
    return perm[:c]


def same_head(p, q, c, ordered):
    return head(p, c) == head(q, c) if ordered else set(head(p, c)) == set(head(q, c))


def window_stats(rec, c=10, m=2):
    """Per-window: where the head settles, and where an online 'm consecutive agreeing peeks' rule would stop."""
    probes = rec["probes"]
    F = rec["final_perm"]
    top = rec["start"] == 0
    ordered = top                      # in the top window the order of the top-10 matters for nDCG@10
    c = min(c, len(F))
    L = max(rec["think_end"] - rec["think_start"], 1)
    # settle: earliest probe index after which every probe matches the final head
    settle_j = len(probes) - 1
    for j in range(len(probes) - 1, -1, -1):
        if same_head(probes[j]["perm"], F, c, ordered):
            settle_j = j
        else:
            break
    settle_tok = probes[settle_j]["k"] - rec["think_start"]
    # online rule: stop at the first probe j >= m whose head equals the previous m probes' heads
    stop_j = len(probes) - 1
    for j in range(m, len(probes)):
        if all(same_head(probes[j]["perm"], probes[j - i]["perm"], c, ordered) for i in range(1, m + 1)):
            stop_j = j
            break
    stop_perm = probes[stop_j]["perm"]
    stop_tok = probes[stop_j]["k"] - rec["think_start"]
    probe_decode = sum(p["ans_tokens"] for p in probes[:stop_j + 1])
    return {
        "qid": rec["qid"], "win": rec["win"], "top": top, "L": L, "truncated": rec["truncated"],
        "settle_tok": settle_tok, "settle_frac": settle_tok / L,
        "final_matches_fullprobe": same_head(probes[-1]["perm"], F, c, ordered),
        "stop_tok": stop_tok, "stop_frac": stop_tok / L, "stop_correct": same_head(stop_perm, F, c, ordered),
        "stop_perm": stop_perm, "stop_rbo": rbo(stop_perm, F, depth=c),
        "full_decode": rec["total_out"], "stop_decode": stop_tok + probe_decode, "n_probes_used": stop_j + 1,
        "nothink_correct": same_head(probes[0]["perm"], F, c, ordered),
    }


def top_window_ndcg(probe_recs, traces_by_key, final_rankings, queries, choose):
    """Approximate end-to-end nDCG@10: keep the full-reasoning ranking below the top window, and replace the
    top window's order by choose(rec) (a permutation). Exact when all lower windows kept the same head."""
    gold = {q["qid"]: q["gold"] for q in queries}
    scores = []
    for rec in probe_recs:
        if rec["start"] != 0:
            continue
        wd = traces_by_key[(rec["qid"], rec["win"])]["window_docids"]
        perm = choose(rec)
        ranking = [wd[i] for i in perm] + final_rankings[rec["qid"]][rec["end"]:]
        scores.append(ndcg_at_k(ranking, gold[rec["qid"]]))
    return sum(scores) / max(len(scores), 1)


def probe_at(rec, extra_tokens):
    """Permutation from the last probe at or before think_start + extra_tokens (fixed-budget truncation)."""
    best = rec["probes"][0]
    for p in rec["probes"]:
        if p["k"] - rec["think_start"] <= extra_tokens:
            best = p
    return best["perm"]


def summarize(probe_recs, traces, final_rankings, queries, bm25_runs, c=10, ms=(1, 2, 3), budgets=(0, 256, 512, 1024, 2048)):
    tk = {(t["qid"], t["win"]): t for t in traces}
    gold = {q["qid"]: q["gold"] for q in queries}
    out = {"n_windows": len(probe_recs), "n_queries": len(final_rankings)}
    out["ndcg_bm25"] = st.mean(ndcg_at_k(bm25_runs[q], gold[q]) for q in final_rankings)
    out["ndcg_full"] = st.mean(ndcg_at_k(final_rankings[q], gold[q]) for q in final_rankings)
    base = [window_stats(r, c, m=2) for r in probe_recs]
    out["mean_reasoning_tokens_per_window"] = st.mean(s["L"] for s in base)
    out["truncated_frac"] = st.mean(s["truncated"] for s in base)
    out["sanity_fullprobe_matches_final"] = st.mean(s["final_matches_fullprobe"] for s in base)
    out["settle_frac_median"] = st.median(s["settle_frac"] for s in base)
    out["frac_windows_settled_by_half"] = st.mean(s["settle_frac"] <= 0.5 for s in base)
    out["frac_windows_settled_at_nothink"] = st.mean(s["settle_tok"] == 0 for s in base)
    out["nothink_head_correct"] = st.mean(s["nothink_correct"] for s in base)
    out["GO"] = out["frac_windows_settled_by_half"] >= 0.5
    out["rule"] = {}
    for m in ms:
        ss = [window_stats(r, c, m=m) for r in probe_recs]
        full = sum(s["full_decode"] for s in ss)
        stop = sum(s["stop_decode"] for s in ss)
        stop_perm = {(s["qid"], s["win"]): s["stop_perm"] for s in ss}
        out["rule"][f"m={m}"] = {
            "head_correct": st.mean(s["stop_correct"] for s in ss),
            "mean_rbo": st.mean(s["stop_rbo"] for s in ss),
            "decode_tokens_saved": 1 - stop / full,
            "ndcg_approx": top_window_ndcg(probe_recs, tk, final_rankings, queries, lambda r: stop_perm[(r["qid"], r["win"])]),
        }
    out["fixed_budget_ndcg_approx"] = {
        b: top_window_ndcg(probe_recs, tk, final_rankings, queries, lambda r, b=b: probe_at(r, b)) for b in budgets}
    return out, base


def plot(base, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = sorted(s["settle_frac"] for s in base)
    ax[0].plot(xs, [(i + 1) / len(xs) for i in range(len(xs))])
    ax[0].axvline(0.5, ls="--", c="gray")
    ax[0].set_xlabel("fraction of reasoning done when the top-10 settles")
    ax[0].set_ylabel("fraction of windows (CDF)")
    ax[0].set_title("When does the ranking settle?")
    fb = summary["fixed_budget_ndcg_approx"]
    ax[1].plot(list(map(int, fb.keys())), list(fb.values()), marker="o", label="fixed budget (truncate)")
    ax[1].axhline(summary["ndcg_full"], ls="--", c="k", label="full reasoning")
    ax[1].axhline(summary["ndcg_bm25"], ls=":", c="gray", label="BM25")
    ax[1].set_xlabel("reasoning tokens allowed in top window")
    ax[1].set_ylabel("nDCG@10 (approx.)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
