"""CPU tests for the online early-exit loop with a fake, chunk-aware reasoning reranker."""
import re, tempfile
from rws.prompts import PROBE_SUFFIX
from rws.early_exit import run_early_exit, load_ee_traces, first_passage_id
from rws.rerank import run_full_reasoning
from test_pipeline import CharTok


class ChunkedFake:
    """Deterministic 'model': its full output is <think>x*LEN</think>\\n<answer>TRUE ORDER</answer>, produced in
    whatever chunk sizes are requested. A peek after r reasoning chars names the true top-1 if r >= SETTLE,
    otherwise a top-1 that changes every 128 chars."""
    def __init__(self, tok, LEN=600, SETTLE=200):
        self.tok, self.LEN, self.SETTLE, self.calls = tok, LEN, SETTLE, []

    def _order(self, prompt):
        user = prompt.split("<|user|>")[1].split("<|assistant|>")[0]
        ids = re.findall(r"\[(\d+)\] doc(\d+)", user)
        return [int(i) for i, _ in sorted(ids, key=lambda x: int(x[1]))]

    def generate(self, prompts, max_tokens, stop=None):
        self.calls.append((len(prompts), max_tokens))
        outs = []
        for p in prompts:
            text = self.tok.decode(p)
            order = self._order(text)
            done = text.split("<|assistant|>")[1]
            ans = " > ".join(f"[{i}]" for i in order) + "</answer>"
            if done.endswith(PROBE_SUFFIX):                      # peek or forced answer
                r = len(done) - len("<think>") - len(PROBE_SUFFIX)
                if r >= self.SETTLE:
                    o = order
                else:
                    k = r // 128 + 1
                    o = order[k:] + order[:k]
                full = " > ".join(f"[{i}]" for i in o) + "</answer>"
                cont, eos = full, False
            else:
                full = "<think>" + "x" * self.LEN + "</think>\n<answer>" + ans
                cont, eos = full[len(done):], True
            out = cont[:max_tokens]
            finish = "length" if len(out) < len(cont) else ("stop" if eos else "length")
            for st in stop or []:
                if st in out:
                    out, finish = out[:out.index(st) + len(st)], "stop"
            outs.append({"token_ids": self.tok.encode(out), "text": out, "finish_reason": finish})
        return outs


def _data(nq=3, nd=40):
    corpus = {f"d{i}": f"doc{i}" for i in range(nd)}
    queries = [{"qid": str(q), "query": f"q{q}", "gold": ["d0"], "excluded": []} for q in range(nq)]
    runs = {str(q): list(corpus)[::-1] for q in range(nq)}
    return queries, corpus, runs


def test_first_passage_id():
    assert first_passage_id("[12] > [3]", 20) == 11
    assert first_passage_id(" 3]", 20) == 2
    assert first_passage_id("[25]", 20) is None and first_passage_id("abc", 20) is None


def test_early_exit_matches_full_and_saves_tokens():
    tok = CharTok()
    queries, corpus, runs = _data()
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        full = run_full_reasoning(ChunkedFake(tok), tok, queries, corpus, runs, d1, log=lambda *_: None)
        be = ChunkedFake(tok)
        ee = run_early_exit(be, tok, queries, corpus, runs, d2, delta=128, log=lambda *_: None)
        assert ee["rankings"] == full["rankings"]            # same final rankings
        recs = load_ee_traces(d2)
        assert len(recs) == 3 * 3 and all(r["stopped_early"] for r in recs)
        # peeks at 128 (wrong), 256 (right), 384 (right) -> stop after 384 chars instead of 600
        assert all(r["reasoning_tokens"] == 384 for r in recs)
        assert all(r["peek_tokens"] <= 3 * 6 for r in recs)
        # resume is a no-op
        assert run_early_exit(be, tok, queries, corpus, runs, d2, log=lambda *_: None)["rankings"] == ee["rankings"]


def test_natural_end_before_agreement():
    tok = CharTok()
    queries, corpus, runs = _data(nq=2)
    with tempfile.TemporaryDirectory() as d:
        ee = run_early_exit(ChunkedFake(tok, LEN=200, SETTLE=10_000), tok, queries, corpus, runs, d,
                            delta=128, log=lambda *_: None)
        recs = load_ee_traces(d)
        assert not any(r["stopped_early"] for r in recs)
        assert all(r["reasoning_tokens"] == len("<think>") + 200 for r in recs)
        for r in ee["rankings"].values():
            assert r[:3] == ["d0", "d1", "d2"]


def test_truncation_forces_answer():
    tok = CharTok()
    queries, corpus, runs = _data(nq=1, nd=20)
    with tempfile.TemporaryDirectory() as d:
        run_early_exit(ChunkedFake(tok, LEN=5000, SETTLE=10_000), tok, queries, corpus, runs, d, delta=128,
                       reasoning_maxlen=512, log=lambda *_: None)
        r = load_ee_traces(d)[0]
        assert r["truncated"] and not r["stopped_early"] and r["reasoning_tokens"] == 512


def test_compare_reports_savings():
    from rws.compare import compare
    from rws.rerank import load_traces
    tok = CharTok()
    queries, corpus, runs = _data()
    with tempfile.TemporaryDirectory() as d:
        full = run_full_reasoning(ChunkedFake(tok), tok, queries, corpus, runs, d, log=lambda *_: None)
        ee = run_early_exit(ChunkedFake(tok), tok, queries, corpus, runs, d, delta=128, log=lambda *_: None)
        r = compare(queries, runs, full, load_traces(d), ee, load_ee_traces(d))
        assert r["ndcg_diff_ee_minus_full"][0] == 0 and r["frac_windows_stopped_early"] == 1.0
        assert 0 < r["decode_tokens_saved"] < 1
