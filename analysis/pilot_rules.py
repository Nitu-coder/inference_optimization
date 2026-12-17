"""Offline sweep of label-free stop rules on the pilot's top windows: stop at the first peek whose ranking agrees
with the previous peek under a looser criterion than 'identical top-10'. Reports nDCG@10 change vs full reasoning
(paired, bootstrap CI) and the share of top-window reasoning tokens skipped (peek cost excluded).
Usage: python analysis/pilot_rules.py RESULTS_DIR GOLD_JSON"""
import gzip, json, math, random, sys
sys.path.insert(0, "."); from rws.metrics import rbo


def ndcg(r, gold, k=10):
    g = set(gold); dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(r[:k]) if d in g)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), k))); return dcg / idcg if idcg else 0.0


def boot(xs, n=4000):
    rnd = random.Random(0); ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return sum(xs) / len(xs), ms[int(.025 * n)], ms[int(.975 * n)]


RULES = {
    "top-10 exact (current)": lambda a, b: a[:10] == b[:10],
    "top-10 set": lambda a, b: set(a[:10]) == set(b[:10]),
    "top-3 exact": lambda a, b: a[:3] == b[:3],
    "top-1": lambda a, b: a[0] == b[0],
    "RBO>=0.9": lambda a, b: rbo(a, b, depth=10) / (1 - 0.9 ** 10) >= 0.9,
    "RBO>=0.8": lambda a, b: rbo(a, b, depth=10) / (1 - 0.9 ** 10) >= 0.8,
}
res_dir, gold = sys.argv[1], json.load(open(sys.argv[2]))
print(f"{'rule':24s}" + "".join(f"{d:>34s}" for d in ["biology", "earth_science", "economics"]))
for name, agree in RULES.items():
    line = f"{name:24s}"
    for dom in ["biology", "earth_science", "economics"]:
        d = f"{res_dir}/{dom}"; final = json.load(open(f"{d}/state.json"))["rankings"]
        diffs, used, total = [], 0, 0
        for p in (json.loads(l) for l in gzip.open(f"{d}/probes.jsonl.gz", "rt")):
            if p["start"] != 0: continue
            F = final[p["qid"]]; n = p["end"]; wd = [None] * n
            for j, i in enumerate(p["final_perm"]): wd[i] = F[j]
            pr = p["probes"]; stop = len(pr) - 1
            for j in range(1, len(pr)):
                if agree(pr[j]["perm"], pr[j - 1]["perm"]): stop = j; break
            perm = pr[stop]["perm"] if stop < len(pr) - 1 else p["final_perm"]   # never stopped -> real answer
            diffs.append(ndcg([wd[i] for i in perm] + F[n:], gold[dom][p["qid"]]) - ndcg(F, gold[dom][p["qid"]]))
            used += pr[stop]["k"] - p["think_start"]; total += p["think_end"] - p["think_start"]
        m, lo, hi = boot(diffs)
        line += f"   dnDCG {m:+.3f} [{lo:+.3f},{hi:+.3f}] skip {1 - used / total:4.0%}"
    print(line)
