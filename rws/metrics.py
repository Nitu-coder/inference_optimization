import math


def ndcg_at_k(ranked_docids, gold, k=10):
    """gold: a set/list of relevant docids (binary, e.g. BRIGHT), or a {docid: grade} dict
    (graded relevance, e.g. TREC DL's 0-3 qrels -> gain = 2**grade - 1, as trec_eval computes it)."""
    if isinstance(gold, dict):
        gains = [gold.get(d, 0) for d in ranked_docids[:k]]
        dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(gold.values(), reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0
    gold = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_docids[:k]) if d in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg > 0 else 0.0


def rbo(a, b, p=0.9, depth=None):
    """Rank-biased overlap (truncated, no extrapolation) between two rankings."""
    depth = depth or min(len(a), len(b))
    s, sa, sb = 0.0, set(), set()
    for d in range(1, depth + 1):
        sa.add(a[d - 1]); sb.add(b[d - 1])
        s += (p ** (d - 1)) * len(sa & sb) / d
    return (1 - p) * s
