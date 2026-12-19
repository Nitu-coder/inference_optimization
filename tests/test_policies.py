"""CPU tests for the step-3 policy runner and evaluation, with the chunk-aware fake reranker from step 2."""
import tempfile
import pytest
from rws.policies import run_policy, load_policy_traces, parse_policy, top_ids, make_groups, TimeUp, POLICIES
from rws.evaluate import evaluate_domain
from test_pipeline import CharTok
from test_early_exit import ChunkedFake, _data


def test_parse_policy_names():
    assert parse_policy("full")["kind"] == "full"
    assert parse_policy("fixed256") == {"name": "fixed256", "kind": "fixed", "delta": 256}
    p = parse_policy("adaptive_top3_p2_d128")
    assert (p["agree_k"], p["patience"], p["delta"]) == (3, 2, 128)
    for name in POLICIES:
        parse_policy(name)
    with pytest.raises(ValueError):
        parse_policy("adaptive_top1")


def test_top_ids():
    assert top_ids("[12] > [3] > [7]", 20, 3) == [11, 2, 6]
    assert top_ids(" 3] > [5]", 20, 1) == [2]
    assert top_ids("[3] > [3] > [1]", 20, 3) is None      # duplicate
    assert top_ids("[3] > [25]", 20, 2) is None           # out of range
    assert top_ids("[3]", 20, 3) is None                  # too short


def test_make_groups():
    lens = {q: 100 for q in "abcde"}
    assert make_groups(list("abcde"), lens, None, 2, 0) == [["a", "b"], ["c", "d"], ["e"]]
    assert make_groups(list("abcde"), lens, 500, 16, 100) == [["a", "b"], ["c", "d"], ["e"]]   # 0.9*500=450


def _run(policy, LEN=600, SETTLE=200, **kw):
    tok = CharTok()
    fake = ChunkedFake(tok, LEN=LEN, SETTLE=SETTLE)
    queries, corpus, runs = _data()
    d = tempfile.mkdtemp()
    st = run_policy(fake, tok, queries, corpus, runs, d, policy, w=20, s=10, max_len=64, log=lambda *a: None, **kw)
    return st, load_policy_traces(d), fake, (queries, runs)


def test_full_policy_one_call_per_window():
    st, tr, fake, _ = _run("full")
    assert st["done_windows"] == 3 and len(tr) == 9
    assert all(t["end_mode"] == "done" and t["reasoning_tokens"] == len("<think>") + 600 and not t["stopped_early"] for t in tr)
    assert len(fake.calls) == 3                            # one generate call per window, all queries together


def test_fixed_policy_forces_answer_at_budget():
    st, tr, _, _ = _run("fixed256")
    assert all(t["stopped_early"] and t["reasoning_tokens"] == 256 and t["peek_tokens"] == 0 for t in tr)
    st2, tr2, _, _ = _run("fixed256", LEN=100)            # reasoning shorter than the budget ends naturally
    assert all(not t["stopped_early"] and t["reasoning_tokens"] == len("<think>") + 100 for t in tr2)


def test_adaptive_policies_stop_when_peeks_agree():
    # peeks at 128 (unsettled), 256, 384 (settled): two agreeing peeks -> stop at 384
    st, tr, _, _ = _run("adaptive_top1_p2_d128")
    assert all(t["stopped_early"] and t["reasoning_tokens"] == 384 for t in tr)
    st3, tr3, _, _ = _run("adaptive_top3_p3_d128")         # patience 3 -> stop at 512
    assert all(t["reasoning_tokens"] == 512 for t in tr3)


def test_same_ranking_and_evaluation():
    res = {p: _run(p) for p in ["full", "fixed256", "adaptive_top1_p2_d128"]}
    assert res["full"][0]["rankings"] == res["fixed256"][0]["rankings"] == res["adaptive_top1_p2_d128"][0]["rankings"]
    queries, runs = res["full"][3]
    ev = evaluate_domain(queries, runs, {p: r[0] for p, r in res.items()}, {p: r[1] for p, r in res.items()})
    a = ev["policies"]["adaptive_top1_p2_d128"]
    assert a["ndcg_diff_vs_full"][0] == 0 and a["ndcg_diff_vs_fixed"]["fixed256"][0] == 0
    assert 0 < a["decode_tokens_saved_vs_full"] < 1 and a["stop_at_tokens"] == {"384": 9}


def test_deadline_stops_at_window_boundary_and_resumes():
    tok = CharTok()
    queries, corpus, runs = _data()
    d = tempfile.mkdtemp()
    with pytest.raises(TimeUp):
        run_policy(ChunkedFake(tok), tok, queries, corpus, runs, d, "fixed256", max_len=64, deadline=1.0,
                   log=lambda *a: None)
    st = run_policy(ChunkedFake(tok), tok, queries, corpus, runs, d, "fixed256", max_len=64, log=lambda *a: None)
    assert st["done_windows"] == 3 and len(load_policy_traces(d)) == 9


def test_no_grouping_without_prefix_cache():
    class Cap(ChunkedFake):
        def kv_capacity_tokens(self): return 1          # would force one item per group
    tok = CharTok()
    queries, corpus, runs = _data()
    f1, f2 = Cap(tok), Cap(tok)
    run_policy(f1, tok, queries, corpus, runs, tempfile.mkdtemp(), "fixed256", max_len=64, log=lambda *a: None)
    run_policy(f2, tok, queries, corpus, runs, tempfile.mkdtemp(), "fixed256", max_len=64, group_for_cache=False,
               log=lambda *a: None)
    assert max(n for n, _ in f1.calls) == 1 and min(n for n, _ in f2.calls) == 3


def test_position_policy_top_window_full_lower_capped():
    st, tr, fake, _ = _run("topfull_low0")
    top = [t for t in tr if t["start"] == 0]
    low = [t for t in tr if t["start"] != 0]
    assert all(t["reasoning_tokens"] == len("<think>") + 600 and not t["stopped_early"] for t in top)
    assert all(t["reasoning_tokens"] == 0 and t["generated_tokens"] == 0 and t["stopped_early"] for t in low)
    st2, tr2, _, _ = _run("topfull_low256")
    assert all(t["reasoning_tokens"] == 256 for t in tr2 if t["start"] != 0)


def test_position_adaptive_policy_top_window_adaptive_lower_zero():
    # Phase 2: lower windows always zero (topfull_low0's confirmed gate); top window stops adaptively
    # like adaptive_top1_p2_d128 does on its own (peeks at 128 unsettled, 256/384 settled -> stop at 384).
    st, tr, fake, _ = _run("topadapt_top1_p2_d128")
    top = [t for t in tr if t["start"] == 0]
    low = [t for t in tr if t["start"] != 0]
    assert all(t["stopped_early"] and t["reasoning_tokens"] == 384 and t["peek_tokens"] > 0 for t in top)
    assert all(t["reasoning_tokens"] == 0 and t["generated_tokens"] == 0 and t["peek_tokens"] == 0
               and t["stopped_early"] for t in low)
