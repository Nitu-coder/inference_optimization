import math
import pytest

from rws.metrics import ndcg_at_k, rbo


def test_ndcg_at_k_binary_unchanged():
    # perfect ranking of 2 relevant docs -> nDCG == 1
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, k=3) == pytest.approx(1.0)
    # relevant doc buried last of 3 -> less than perfect
    assert 0 < ndcg_at_k(["c", "b", "a"], {"a"}, k=3) < 1
    # no relevant docs at all -> 0 (idcg == 0 short-circuit)
    assert ndcg_at_k(["a", "b"], set(), k=2) == 0.0


def test_ndcg_at_k_graded_matches_trec_eval_formula():
    ranked = ["a", "b", "c"]
    gold = {"a": 3, "b": 0, "c": 1}          # dict -> graded branch
    gains = [gold[d] for d in ranked]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(gold.values(), reverse=True)))
    assert ndcg_at_k(ranked, gold, k=3) == pytest.approx(dcg / idcg)

    # ideal order (already sorted by grade) -> nDCG == 1
    assert ndcg_at_k(["a", "c", "b"], gold, k=3) == pytest.approx(1.0)
    # doc missing from qrels is treated as grade 0, not an error; idcg still uses all k=2 ideal grades (3, 1)
    ranked2 = ["z", "a"]
    gains2 = [gold.get(d, 0) for d in ranked2]
    dcg2 = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains2))
    idcg2 = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(gold.values(), reverse=True)[:2]))
    assert ndcg_at_k(ranked2, gold, k=2) == pytest.approx(dcg2 / idcg2)
    # all-zero qrels -> 0 (idcg == 0 short-circuit), same as the binary branch
    assert ndcg_at_k(["a", "b"], {"a": 0, "b": 0}, k=2) == 0.0


def test_rbo_identical_and_disjoint():
    # this is the truncated, non-extrapolated variant (see the docstring in rws/metrics.py): even
    # identical rankings don't normalize to 1.0 at finite depth, only disjoint rankings hit exactly 0.
    assert rbo(["a", "b"], ["c", "d"]) == pytest.approx(0.0)
    same = rbo(["a", "b", "c"], ["a", "b", "c"])
    partial = rbo(["a", "b", "c"], ["a", "c", "b"])
    disjoint = rbo(["a", "b", "c"], ["d", "e", "f"])
    assert disjoint == 0.0 < partial < same
