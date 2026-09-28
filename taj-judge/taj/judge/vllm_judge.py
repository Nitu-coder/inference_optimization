"""Two-tier judge client for a vLLM server (OpenAI-compatible /v1/completions).

NOT TESTED against a live server yet (no GPU in the authoring environment).

Server (4 judge GPUs), prefix caching on, cached-token counts reported:
    vllm serve Qwen/Qwen3-8B --tensor-parallel-size 1 --data-parallel-size 4 \
        --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20

Tier 1: non-thinking chat template, 1 generated token, P(yes) from top logprobs.
Tier 2: thinking template, generate <= `think_budget` tokens stopping at
        </think>, then force `</think>\n\n{"satisfied": ` and read true/false
        from the next-token logprobs. This caps thinking exactly and never
        needs JSON repair; the second request hits the prefix cache.
"""
import asyncio
import math
import time
from dataclasses import dataclass

import httpx
from transformers import AutoTokenizer

from .prompts import TIER1_SUFFIX, TIER1_SYSTEM, TIER2_SYSTEM, criterion_text, tier_messages

YES = {"yes", "Yes", " yes", " Yes", "YES"}
NO = {"no", "No", " no", " No", "NO"}
TRUE = {"true", " true"}
FALSE = {"false", " false"}


def _two_way(top, pos, neg):
    """Renormalised probability of `pos` vs `neg` from a top-logprobs dict."""
    p = sum(math.exp(v) for k, v in top.items() if k in pos)
    n = sum(math.exp(v) for k, v in top.items() if k in neg)
    return 0.5 if p + n == 0 else p / (p + n)


@dataclass
class CellResult:
    p_yes: float = float("nan")
    satisfied: int = -1
    prefill_tokens: int = 0
    cached_tokens: int = 0
    decode_tokens: int = 0
    latency_ms: float = 0.0


class TwoTierJudge:
    def __init__(self, base_url="http://localhost:8000/v1", model="Qwen/Qwen3-8B",
                 think_budget=256, concurrency=512, timeout=600):
        self.url = base_url.rstrip("/") + "/completions"
        self.model = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.think_budget = think_budget
        self.sem = asyncio.Semaphore(concurrency)
        self.client = httpx.AsyncClient(timeout=timeout)

    def _prompt(self, messages, thinking):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=thinking)

    async def _complete(self, prompt, **kw):
        body = dict(model=self.model, prompt=prompt, temperature=0.0, **kw)
        async with self.sem:
            r = await self.client.post(self.url, json=body)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _usage(resp):
        u = resp.get("usage") or {}
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        return u.get("prompt_tokens", 0), cached, u.get("completion_tokens", 0)

    async def tier1(self, question, reference, response, criterion) -> CellResult:
        t = time.perf_counter()
        msgs = tier_messages(TIER1_SYSTEM, question, reference, response,
                             criterion_text(criterion), TIER1_SUFFIX)
        resp = await self._complete(self._prompt(msgs, thinking=False), max_tokens=1, logprobs=20)
        top = resp["choices"][0]["logprobs"]["top_logprobs"][0]
        pre, cached, dec = self._usage(resp)
        return CellResult(p_yes=_two_way(top, YES, NO), prefill_tokens=pre, cached_tokens=cached,
                          decode_tokens=dec, latency_ms=1000 * (time.perf_counter() - t))

    async def tier2(self, question, reference, response, criterion) -> CellResult:
        t = time.perf_counter()
        msgs = tier_messages(TIER2_SYSTEM, question, reference, response, criterion_text(criterion))
        prompt = self._prompt(msgs, thinking=True)
        r1 = await self._complete(prompt, max_tokens=self.think_budget, stop=["</think>"])
        thought = r1["choices"][0]["text"]
        r2 = await self._complete(prompt + thought + '</think>\n\n{"satisfied": ',
                                  max_tokens=1, logprobs=20)
        p_true = _two_way(r2["choices"][0]["logprobs"]["top_logprobs"][0], TRUE, FALSE)
        pre1, cached1, dec1 = self._usage(r1)
        _, _, dec2 = self._usage(r2)
        # r2's prompt is fully cached (prompt + thought) except the forced suffix; the
        # suffix is ~6 tokens, so we account r1's prefill and both decodes.
        return CellResult(p_yes=p_true, satisfied=int(p_true >= 0.5), prefill_tokens=pre1,
                          cached_tokens=cached1, decode_tokens=dec1 + dec2,
                          latency_ms=1000 * (time.perf_counter() - t))

    async def judge_answer(self, question, reference, response, criteria, tiers=("tier1", "tier2")):
        """All criteria of one answer. Criteria of the same answer are sent
        together so they share the cached prefix (plan D4)."""
        out = {}
        for tier in tiers:
            fn = getattr(self, tier)
            out[tier] = await asyncio.gather(*[fn(question, reference, response, c) for c in criteria])
        return out

    async def aclose(self):
        await self.client.aclose()
