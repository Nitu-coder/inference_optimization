"""CPU correctness test for HFBackend.generate_chunked_with_peeks (the Phase 2 rescue attempt: a genuine
online chunk+peek+continue loop over one persistent, crop-able KV cache per sequence -- see that method's
docstring and rws/policies.py's _run_group for why this exists and what it replaces).

Uses a tiny real transformer (random weights, CPU) rather than a text-based fake: the thing worth proving
here is the low-level cache bookkeeping (prefill, per-token forward, peek-then-crop rollback, resuming the
chunk loop with the pre-peek `next_id`), which a stateless text fake can't exercise. The model never learns
real "</think>" behavior, so every run below ends by hitting reasoning_maxlen or a forced peek-agreement
stop -- both real code paths in run_policy.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers import GPT2Config, GPT2LMHeadModel
from test_pipeline import CharTok
from rws.backend import HFBackend

VOCAB, EOS = 128, 0


def _model():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=512, n_embd=32, n_layer=2, n_head=2, n_inner=64,
                     bos_token_id=EOS, eos_token_id=EOS)
    m = GPT2LMHeadModel(cfg)
    m.eval()
    return m


def _backend(model):
    be = HFBackend.__new__(HFBackend)
    be.torch, be.model, be.tokenizer = torch, model, CharTok()
    be.eos_ids, be.pad_id, be.first_device, be.batch_size = {EOS}, EOS, torch.device("cpu"), 4
    return be


def _reference_tokens(model, prompt_ids, n):
    """Plain greedy decode of n tokens, no peeking -- the ground truth generate_chunked_with_peeks must match
    exactly whenever no peek-triggered stop fires, proving crop() restores the pre-peek cache state exactly."""
    from transformers import DynamicCache
    cache = DynamicCache()
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([prompt_ids]), past_key_values=cache, use_cache=True, logits_to_keep=1)
    next_id = int(out.logits[0, -1].argmax())
    toks = []
    for _ in range(n):
        toks.append(next_id)
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([[next_id]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        next_id = int(out.logits[0, -1].argmax())
    return toks


def _items(prompts):
    return [{"pids": tok.encode(p), "wdocs": list(range(5))} for p in prompts for tok in [CharTok()]]


PROMPT = "<|user|>q [1] docA [2] docB [3] docC<|assistant|>"


def test_matches_naive_reference_when_peeks_never_agree():
    model = _model()
    be = _backend(model)
    ref = _reference_tokens(model, CharTok().encode(PROMPT), 40)
    items = _items([PROMPT])
    be.generate_chunked_with_peeks(items, delta=3, agree_k=1, patience=1000, reasoning_maxlen=40,
                                   answer_max_tokens=5, suffix_ids=CharTok().encode("</think><answer>"),
                                   top_ids_fn=lambda text, n, k: None)
    it = items[0]
    assert it["mode"] == "finish_forced" and it["truncated"] and not it["stopped_early"]
    assert it["reasoning_tokens"] == 40 and it["out"] == ref
    assert it["peek_tokens"] > 0 and len(it["peeks"]) > 0          # peeks happened, just never agreed


def test_peek_agreement_stops_early_and_prefix_still_matches_reference():
    model = _model()
    be = _backend(model)
    ref = _reference_tokens(model, CharTok().encode(PROMPT), 40)
    items = _items([PROMPT])
    be.generate_chunked_with_peeks(items, delta=3, agree_k=1, patience=2, reasoning_maxlen=40,
                                   answer_max_tokens=5, suffix_ids=CharTok().encode("</think><answer>"),
                                   top_ids_fn=lambda text, n, k: "AGREED")          # always "agrees" -> stop ASAP
    it = items[0]
    assert it["stopped_early"] and it["mode"] == "finish_forced"
    assert 0 < it["reasoning_tokens"] < 40
    assert it["out"] == ref[:it["reasoning_tokens"]]               # cache rollback never perturbed the trace
    assert len(it["answer_ids"]) == 5                               # random weights: answer runs the full budget


def test_items_processed_independently_in_one_call():
    model = _model()
    be = _backend(model)
    p2 = "<|user|>q2 [1] docX [2] docY<|assistant|>"
    items = _items([PROMPT, p2])
    be.generate_chunked_with_peeks(items, delta=4, agree_k=1, patience=1000, reasoning_maxlen=17,
                                   answer_max_tokens=3, suffix_ids=CharTok().encode("</think><answer>"),
                                   top_ids_fn=lambda text, n, k: None)
    ref0 = _reference_tokens(model, CharTok().encode(PROMPT), 17)
    ref1 = _reference_tokens(model, CharTok().encode(p2), 17)
    assert items[0]["out"] == ref0 and items[1]["out"] == ref1
    assert items[0]["reasoning_tokens"] == items[1]["reasoning_tokens"] == 17
