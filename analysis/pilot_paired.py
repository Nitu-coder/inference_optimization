"""Paired, per-query analysis of the step-1 pilot (top window early stop vs full reasoning), with bootstrap CIs.
Usage: python analysis/pilot_paired.py RESULTS_DIR GOLD_JSON"""
import gzip, json, math, random, sys
from collections import defaultdict


def ndcg(r, gold, k=10):
    g = set(gold)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(r[:k]) if d in g)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg if idcg else 0.0


def boot(xs, n=5000, seed=0):
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return sum(xs) / len(xs), ms[int(.025 * n)], ms[int(.975 * n)]


res_dir, gold_path = sys.argv[1], sys.argv[2]
gold_all = json.load(open(gold_path))
out = {}
for dom in ["biology", "earth_science", "economics"]:
    d = f"{res_dir}/{dom}"
    final = json.load(open(f"{d}/state.json"))["rankings"]
    bm25 = json.load(open(f"{d}/bm25.json"))
    gold = gold_all[dom]
    probes = [json.loads(l) for l in gzip.open(f"{d}/probes.jsonl.gz", "rt")]
    top = {p["qid"]: p for p in probes if p["start"] == 0}
    rows = defaultdict(dict)
    for qid, p in top.items():
        F = final[qid]
        n = p["end"]
        wd = [None] * n                       # reconstruct the top window's input order from the final ranking
        for j, i in enumerate(p["final_perm"]):
            wd[i] = F[j]
        rest = F[n:]
        rows[qid]["full"] = ndcg(F, gold[qid])
        rows[qid]["bm25"] = ndcg(bm25[qid], gold[qid])
        L = p["think_end"] - p["think_start"]
        for pr in p["probes"]:
            extra = pr["k"] - p["think_start"]
            v = ndcg([wd[i] for i in pr["perm"]] + rest, gold[qid])
            rows[qid].setdefault("curve", []).append((extra, extra / max(L, 1), v))
        rows[qid]["end_probe"] = rows[qid]["curve"][-1][2]
        rows[qid]["nothink"] = rows[qid]["curve"][0][2]
        rows[qid]["L"] = L
        # score-settle: earliest checkpoint after which nDCG@10 never differs from the full-reasoning nDCG
        c = rows[qid]["curve"]
        j = len(c) - 1
        while j > 0 and abs(c[j - 1][2] - rows[qid]["full"]) < 1e-9:
            j -= 1
        rows[qid]["score_settle_frac"] = c[j][1] if abs(c[j][2] - rows[qid]["full"]) < 1e-9 else 1.0

    def at_budget(r, b):
        best = r["curve"][0][2]
        for extra, _, v in r["curve"]:
            if extra <= b:
                best = v
        return best

    qs = sorted(rows)
    o = {"n": len(qs), "L_top_mean": sum(rows[q]["L"] for q in qs) / len(qs)}
    for name, f in [("bm25", lambda r: r["bm25"]), ("full", lambda r: r["full"]), ("nothink(top win)", lambda r: r["nothink"]),
                    ("@256(top win)", lambda r: at_budget(r, 256)), ("@512(top win)", lambda r: at_budget(r, 512))]:
        o[name] = boot([f(rows[q]) for q in qs])
    for name, f in [("nothink - full", lambda r: r["nothink"] - r["full"]),
                    ("@256 - full", lambda r: at_budget(r, 256) - r["full"]),
                    ("@512 - full", lambda r: at_budget(r, 512) - r["full"])]:
        o["diff " + name] = boot([f(rows[q]) for q in qs])
    o["queries where nothink == full"] = sum(abs(rows[q]["nothink"] - rows[q]["full"]) < 1e-9 for q in qs) / len(qs)
    o["queries where @256 == full"] = sum(abs(at_budget(rows[q], 256) - rows[q]["full"]) < 1e-9 for q in qs) / len(qs)
    o["score_settle_frac median"] = sorted(rows[q]["score_settle_frac"] for q in qs)[len(qs) // 2]
    o["score settled by half"] = sum(rows[q]["score_settle_frac"] <= .5 for q in qs) / len(qs)
    out[dom] = o

for dom, o in out.items():
    print(f"\n## {dom}  (n={o['n']} queries, top-window reasoning {o['L_top_mean']:.0f} tok)")
    for k, v in o.items():
        if isinstance(v, tuple):
            print(f"  {k:24s} {v[0]:+.3f}  [95% CI {v[1]:+.3f}, {v[2]:+.3f}]")
        elif k not in ("n", "L_top_mean"):
            print(f"  {k:30s} {v:.2f}")
json.dump(out, open(f"{res_dir}/paired_analysis.json", "w"), indent=1)
