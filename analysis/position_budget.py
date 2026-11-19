"""Position-aware reasoning budget, simulated on the saved step-1 traces (no GPU needed).

Idea: with sliding windows (w=20, s=10, back to front), only the last window [0,20) writes the final top-10.
The 8 lower windows only decide which documents get carried up to it. So spend the reasoning budget by window
position: e.g. full reasoning for the top window, little or none for the lower windows.

Data: results/step1/<run>/<domain>/probes.jsonl.gz. For every (query, window) of the full-reasoning run, it holds
the ranking the model gives when its reasoning is cut after k tokens (k = 0 is "no thinking", then every 256
tokens, and the full trace).

Simulation (replay): start from BM25 and slide the windows as the reranker does. Window i uses the probe ranking at
that window's budget. If an earlier window was cut short, window i may see different documents than in the full run,
and we have no model output for that input. Then docs the original window saw are ordered by the probe ranking, and
docs it never saw keep their incoming position (stable sort on the key = probe rank if known, else incoming position).
With full budget everywhere this reproduces the real full run exactly (checked below). The more inputs change, the
more approximate it gets; the fraction of changed docs is reported per policy.

Usage: python analysis/position_budget.py results/step1/20261118-1137-pilot20"""
import ast, gzip, json, math, random, sys
from collections import defaultdict

W, S = 20, 10


def schedule(n, w=W, s=S):
    out, end, start = [], n, n - w
    while end > 0 and start + s != 0:
        start = max(start, 0)
        out.append((start, end))
        end -= s
        start -= s
    return out


def ndcg(r, gold, k=10):
    g = set(gold)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(r[:k]) if d in g)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg if idcg else 0.0


def boot(xs, n=5000, seed=0):
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(sum(xs) / len(xs), 4), round(ms[int(.025 * n)], 4), round(ms[int(.975 * n)], 4)]


def load(dom_dir):
    probes = defaultdict(dict)
    for line in gzip.open(f"{dom_dir}/probes.jsonl.gz", "rt"):
        p = json.loads(line)
        ps = p["probes"] if isinstance(p["probes"], list) else ast.literal_eval(p["probes"])
        # checkpoints by reasoning tokens used (k - think_start); the last one is the full trace
        cps = sorted(((c["k"] - p["think_start"], c["perm"]) for c in ps), key=lambda x: x[0])
        probes[p["qid"]][p["win"]] = {"cps": cps, "final_perm": p["final_perm"],
                                      "full_tokens": p["think_end"] - p["think_start"]}
    return probes


def perm_at(rec, budget):
    """(perm, reasoning tokens used) when reasoning is cut at `budget` tokens (None = full)."""
    if budget is None or budget >= rec["full_tokens"]:
        return rec["final_perm"], rec["full_tokens"]
    best = rec["cps"][0]
    for k, perm in rec["cps"]:
        if k <= budget:
            best = (k, perm)
    return best[1], best[0]


def replay(bm25_run, recs, budgets):
    """budgets: list (one per window, in processing order) of token budgets (None = full).
    Returns final ranking, reasoning tokens used, fraction of window inputs that differ from the full run."""
    full_rank, cur = list(bm25_run), list(bm25_run)
    used, changed, total = 0, 0, 0
    for wi, (a, b) in enumerate(schedule(len(cur))):
        rec = recs[wi]
        orig_in = full_rank[a:b]                              # the full run's input to this window
        perm_full = rec["final_perm"]
        full_rank = full_rank[:a] + [orig_in[i] for i in perm_full] + full_rank[b:]
        perm, k = perm_at(rec, budgets[wi])
        used += k
        ordered = [orig_in[i] for i in perm]                  # the probe ranking, as doc ids
        key = {d: r for r, d in enumerate(ordered)}
        inp = cur[a:b]
        changed += sum(d not in key for d in inp)
        total += len(inp)
        out = sorted(range(len(inp)), key=lambda j: (key.get(inp[j], j), j))
        cur = cur[:a] + [inp[j] for j in out] + cur[b:]
    return cur, used, changed / max(total, 1), full_rank


def main(run_dir):
    gold_all = json.load(open(f"{run_dir}/gold_qrels.json"))
    n_win = 9
    top = n_win - 1
    F, Z = None, 0
    policies = {
        "full everywhere": [F] * n_win,
        "256 everywhere": [256] * n_win,
        "no-think everywhere": [Z] * n_win,
        "top full, lower 256": [256] * top + [F],
        "top full, lower no-think": [Z] * top + [F],
        "top 2 full, lower no-think": [Z] * (top - 1) + [F, F],
        "top 256, lower no-think": [Z] * top + [256],
        "top 512, lower no-think": [Z] * top + [512],
    }
    report = {}
    for dom in ["biology", "earth_science", "economics"]:
        d = f"{run_dir}/{dom}"
        probes = load(d)
        bm25 = json.load(open(f"{d}/bm25.json"))
        state = json.load(open(f"{d}/state.json"))["rankings"]
        gold = gold_all[dom]
        qids = sorted(probes, key=int)
        res = {}
        base = None
        for name, budgets in policies.items():
            scores, toks, chg = [], 0, []
            for q in qids:
                r, used, c, full_rank = replay(bm25[q], probes[q], budgets)
                if name == "full everywhere":
                    assert r == full_rank == state[q], f"replay does not reproduce the full run for {dom}/{q}"
                scores.append(ndcg(r, gold[q]))
                toks += used
                chg.append(c)
            if base is None:
                base, base_toks = scores, toks
            res[name] = {"ndcg": boot(scores), "diff_vs_full": boot([x - y for x, y in zip(scores, base)]),
                         "reasoning_tokens_saved": round(1 - toks / base_toks, 3),
                         "frac_window_docs_unseen": round(sum(chg) / len(chg), 3)}
        report[dom] = res
        print(f"\n== {dom} ({len(qids)} queries) ==")
        print(f"{'policy':28s} {'nDCG@10':>8s} {'diff vs full [95% CI]':>28s} {'tokens saved':>13s} {'approx.':>8s}")
        for name, r in res.items():
            dv = r["diff_vs_full"]
            print(f"{name:28s} {r['ndcg'][0]:8.3f} {dv[0]:+9.3f} [{dv[1]:+.3f}, {dv[2]:+.3f}] "
                  f"{r['reasoning_tokens_saved']:12.0%} {r['frac_window_docs_unseen']:8.0%}")
    json.dump(report, open(f"{run_dir}/position_budget.json", "w"), indent=1)
    print(f"\nwrote {run_dir}/position_budget.json  ('approx.' = share of window docs the saved traces never saw)")


if __name__ == "__main__":
    main(sys.argv[1])
