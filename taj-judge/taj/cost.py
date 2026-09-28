"""Judge GPU-seconds model used to price every method on the same logs.

cost = c_prefill * uncached_prefill_tokens + c_decode * decode_tokens

Tier 2 pays an answer's uncached prefix once if *any* of its cells is
selected (prefix cache), plus criterion tokens + thinking tokens per cell.
Tier 1 pays every answer's prefix, plus criterion + a short suffix and one
decode step per cell. Replay reports two prefix-sharing
scenarios: "conservative" (Tier 2 re-prefills every touched answer) and
"shared" (the answer prefix is still in the prefix cache from Tier 1, the
plan's Section 3.1 premise). Go/No-Go uses the conservative number.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

TIER1_SUFFIX_TOKENS = 8  # "Answer yes or no:" + template tokens


@dataclass
class CostModel:
    # GPU-seconds per token. Defaults are rough Qwen3-8B / H100 / vLLM numbers;
    # replace with `fit_from_logs` on real data.
    c_prefill: float = 7e-5
    c_decode: float = 3.5e-4

    def tier2(self, prefix_uncached, crit_tokens, decode_tokens, aid, mask):
        """Tier-2 cost of the cells in `mask`, split into
        (answer-prefix prefill, criterion prefill, decode). The prefix is paid
        once per answer that has at least one selected cell."""
        touched = np.zeros(prefix_uncached.shape[0], dtype=bool)
        touched[aid[mask]] = True
        return (self.c_prefill * prefix_uncached[touched].sum(),
                self.c_prefill * crit_tokens[mask].sum(),
                self.c_decode * decode_tokens[mask].sum())

    def tier1(self, prefix_uncached, crit_tokens):
        pre = prefix_uncached.sum() + (crit_tokens + TIER1_SUFFIX_TOKENS).sum()
        dec = len(crit_tokens)
        return self.c_prefill * pre + self.c_decode * dec

    @classmethod
    def fit_from_logs(cls, cells, steps):
        """Non-negative least squares of per-step judge_gpu_seconds on
        uncached prefill tokens and decode tokens (S0 logs)."""
        g = cells.assign(unc=cells.tier2_prefill_tokens - cells.tier2_cached_tokens)
        agg = g.groupby("step").agg(unc=("unc", "sum"), dec=("tier2_decode_tokens", "sum"))
        agg = agg.join(steps.set_index("step")["judge_gpu_seconds"], how="inner")
        coef, _ = nnls(agg[["unc", "dec"]].to_numpy(float), agg.judge_gpu_seconds.to_numpy(float))
        return cls(c_prefill=float(coef[0]), c_decode=float(coef[1]))
