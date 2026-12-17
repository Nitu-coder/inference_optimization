"""CPU-only end-to-end test of the PoC pipeline with a fake tokenizer and a fake 'reasoning reranker'.
The fake model's interim answer becomes correct after a known number of reasoning tokens, so we can check
that the analysis recovers that settle point. Run: python -m pytest -q tests"""
import json, random, re, tempfile
from rws.prompts import PROBE_SUFFIX, parse_permutation
from rws.rerank import run_full_reasoning, load_traces, window_schedule
from rws.probe import run_probes, load_probes, think_span
from rws.analysis import summarize


class CharTok:
    """1 character = 1 token."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in msgs) + "<|assistant|>"
    def encode(self, s, add_special_tokens=False): return [ord(c) for c in s]
    def decode(self, ids): return "".join(chr(i) for i in ids)
    def tokenize(self, s): return list(s)
    def convert_tokens_to_string(self, toks): return "".join(toks)


class FakeReranker:
    """True relevance = the number in 'docN' (lower N = more relevant). Reasoning is 400 chars long; an interim
    answer is the true order after SETTLE chars of reasoning, and a wrong (reversed) order before that."""
    SETTLE, LEN = 1500, 4000
    def __init__(self, tok, constant_wrong=False): self.tok, self.constant_wrong = tok, constant_wrong
    def _order(self, prompt):
        user = prompt.split("<|user|>")[1]
        ids = re.findall(r"\[(\d+)\] doc(\d+)", user)
        return [int(i) for i, _ in sorted(ids, key=lambda x: int(x[1]))]
    def generate(self, prompts, max_tokens, stop=None):
        outs = []
        for p in prompts:
            text = self.tok.decode(p)
            order = self._order(text)
            if text.endswith(PROBE_SUFFIX):
                reasoning = text.split("<|assistant|>")[1]
                n_reason = len(reasoning) - len("<think>") - len(PROBE_SUFFIX)
                if n_reason >= self.SETTLE:
                    o = order
                elif self.constant_wrong:
                    o = order[::-1]
                else:                                   # early peeks keep changing, like a model still deciding
                    r = n_reason // 500 + 1
                    o = order[r:] + order[:r]
                ans = " > ".join(f"[{i}]" for i in o) + "</answer>"
                outs.append({"token_ids": self.tok.encode(ans), "text": ans, "finish_reason": "stop"})
            else:
                ans = "<think>" + "x" * self.LEN + "</think>\n<answer>" + " > ".join(f"[{i}]" for i in order) + "</answer>"
                outs.append({"token_ids": self.tok.encode(ans), "text": ans, "finish_reason": "stop"})
        return outs


def test_window_schedule():
    assert window_schedule(100) == [(80, 100), (70, 90), (60, 80), (50, 70), (40, 60), (30, 50), (20, 40), (10, 30), (0, 20)]
    assert window_schedule(15) == [(0, 15)]


def test_parse_permutation():
    assert parse_permutation("<think>a [9]</think>\n<answer>[3] > [1] > [3] > [99]</answer>", 4) == [2, 0, 1, 3]
    assert parse_permutation("<think> never closed", 3) == [0, 1, 2]
    assert parse_permutation("[2] > [1]</answer>", 3, answer_only=True) == [1, 0, 2]


def test_end_to_end():
    tok = CharTok()
    be = FakeReranker(tok)
    random.seed(0)
    corpus = {f"d{i}": f"doc{i}" for i in range(100)}
    queries, runs = [], {}
    for q in range(5):
        ids = list(corpus)
        random.shuffle(ids)
        runs[str(q)] = ids
        queries.append({"qid": str(q), "query": f"q{q}", "gold": ["d0", "d1", "d2"], "excluded": []})
    with tempfile.TemporaryDirectory() as d:
        state = run_full_reasoning(be, tok, queries, corpus, runs, d, log=lambda *_: None)
        # resume is a no-op once finished
        state2 = run_full_reasoning(be, tok, queries, corpus, runs, d, log=lambda *_: None)
        assert state2["rankings"] == state["rankings"]
        for r in state["rankings"].values():
            assert r[:3] == ["d0", "d1", "d2"] and len(set(r)) == 100
        traces = load_traces(d)
        assert len(traces) == 5 * 9
        ts, te = think_span(tok, traces[0]["out_ids"], traces[0]["out_text"])
        assert te - ts == FakeReranker.LEN
        run_probes(be, tok, traces, d, delta=500, log=lambda *_: None)
        run_probes(be, tok, traces, d, delta=500, log=lambda *_: None)   # resume: nothing new
        probes = load_probes(d)
        assert len(probes) == len(traces)
        s, base = summarize(probes, traces, state["rankings"], queries, runs)
        assert s["sanity_fullprobe_matches_final"] == 1.0
        assert s["ndcg_full"] == 1.0
        # settles at the first checkpoint >= 1500 tokens: checkpoint 1500 -> 1500/4000 of the trace
        assert abs(s["settle_frac_median"] - 1500 / 4000) < 1e-9
        assert s["GO"]
        assert s["rule"]["m=2"]["head_correct"] == 1.0 and s["rule"]["m=2"]["ndcg_approx"] == 1.0
        assert s["rule"]["m=2"]["decode_tokens_saved"] > 0.2
        assert s["fixed_budget_ndcg_approx"][0] < 1.0      # no-think is wrong for this fake model


def test_stable_but_wrong_is_reported():
    """Peeks that agree on a wrong ranking fool the stop rule; the analysis must report it, not hide it."""
    tok = CharTok()
    be = FakeReranker(tok, constant_wrong=True)
    corpus = {f"d{i}": f"doc{i}" for i in range(20)}
    queries = [{"qid": "0", "query": "q", "gold": ["d0"], "excluded": []}]
    runs = {"0": list(corpus)[::-1]}
    with tempfile.TemporaryDirectory() as d:
        state = run_full_reasoning(be, tok, queries, corpus, runs, d, log=lambda *_: None)
        traces = load_traces(d)
        run_probes(be, tok, traces, d, delta=500, log=lambda *_: None)
        s, _ = summarize(load_probes(d), traces, state["rankings"], queries, runs)
        assert s["rule"]["m=2"]["head_correct"] == 0.0
        assert s["rule"]["m=2"]["ndcg_approx"] < s["ndcg_full"]


def test_bm25_excludes_ids():
    from rws.data import bm25_topk
    corpus = {"a": "the cat sat on the mat", "b": "dogs chase cats", "c": "stock markets fell", "d": "cat food prices"}
    qs = [{"qid": "1", "query": "cat", "gold": ["a"], "excluded": ["d"]}]
    run = bm25_topk(qs, corpus, k=2)["1"]
    assert "d" not in run and set(run) == {"a", "b"}   # "cats" stems to "cat"


class FakeRerankerWithProbeTrace(FakeReranker):
    """Same fake model, but exposes probe_trace like HFBackend, to test that code path in run_probes."""
    def probe_trace(self, prompt_ids, out_ids, ks, suffix_ids, max_tokens, stop):
        outs = self.generate([prompt_ids + out_ids[:k] + suffix_ids for k in ks], max_tokens, stop)
        return dict(zip(ks, outs))


def test_probe_trace_path_matches_batched_path():
    tok = CharTok()
    corpus = {f"d{i}": f"doc{i}" for i in range(40)}
    queries = [{"qid": "0", "query": "q", "gold": ["d0"], "excluded": []}]
    runs = {"0": list(corpus)[::-1]}
    res = []
    for be in (FakeReranker(tok), FakeRerankerWithProbeTrace(tok)):
        with tempfile.TemporaryDirectory() as d:
            run_full_reasoning(be, tok, queries, corpus, runs, d, log=lambda *_: None)
            run_probes(be, tok, load_traces(d), d, delta=500, log=lambda *_: None)
            res.append(sorted((p["win"], json.dumps(p["probes"])) for p in load_probes(d)))
    assert res[0] == res[1]
