"""Flat, vectorised view of one training step's cell log."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .rewards import ADV_EPS


@dataclass
class StepData:
    step: int
    # per cell
    gid: np.ndarray        # group index (0..n_groups-1)
    aid: np.ndarray        # answer index (0..n_answers-1)
    w: np.ndarray
    cat: np.ndarray
    p1: np.ndarray         # raw Tier-1 P(yes)
    y: np.ndarray          # Tier-2 verdict (gold, = S0)
    crit_id: np.ndarray
    crit_tokens: np.ndarray
    decode_tokens: np.ndarray
    # per answer
    ans_gid: np.ndarray
    prefix_uncached: np.ndarray
    # per group
    Z: np.ndarray
    group_size: np.ndarray

    @property
    def n_cells(self):
        return len(self.w)

    @property
    def n_groups(self):
        return len(self.Z)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "StepData":
        df = df.sort_values(["prompt_id", "response_id", "criterion_id"], kind="stable")
        gid = df.groupby("prompt_id", sort=False).ngroup().to_numpy()
        aid = df.groupby(["prompt_id", "response_id"], sort=False).ngroup().to_numpy()
        w = df.weight.to_numpy(float)
        n_ans = aid.max() + 1
        ans_gid = np.zeros(n_ans, dtype=int)
        ans_gid[aid] = gid
        unc = (df.tier2_prefill_tokens - df.tier2_cached_tokens).to_numpy(float)
        crit = df.criterion_tokens.to_numpy(float)
        prefix_unc = np.clip(np.bincount(aid, unc - crit, minlength=n_ans), 0, None)
        # Z per group: sum of positive weights of ONE answer's criteria.
        first_ans = np.zeros(gid.max() + 1, dtype=int) - 1
        for a in range(n_ans):
            if first_ans[ans_gid[a]] < 0:
                first_ans[ans_gid[a]] = a
        is_first = first_ans[gid] == aid
        Z = np.bincount(gid[is_first], np.where(w[is_first] > 0, w[is_first], 0.0))
        return cls(
            step=int(df.step.iloc[0]), gid=gid, aid=aid, w=w,
            cat=df.category.to_numpy(), p1=df.tier1_p_yes.to_numpy(float),
            y=df.tier2_satisfied.to_numpy(float),
            crit_id=df.criterion_id.to_numpy(), crit_tokens=crit,
            decode_tokens=df.tier2_decode_tokens.to_numpy(float),
            ans_gid=ans_gid, prefix_uncached=prefix_unc, Z=Z,
            group_size=np.bincount(ans_gid),
        )

    # ---- vectorised reward / advantage helpers ----
    def rewards(self, v):
        """Per-answer reward r = sum_k w v / Z."""
        n_ans = len(self.ans_gid)
        return np.bincount(self.aid, self.w * v, minlength=n_ans) / self.Z[self.ans_gid]

    def group_std(self, r, ddof=1):
        g = self.ans_gid
        n = self.group_size
        mean = np.bincount(g, r) / n
        var = np.bincount(g, (r - mean[g]) ** 2) / np.maximum(n - ddof, 1)
        return mean, np.sqrt(var)

    def advantages(self, r, zero_groups=None, ddof=1):
        mean, std = self.group_std(r, ddof)
        g = self.ans_gid
        const = np.bincount(g, np.abs(r - mean[g]) > 1e-12) == 0
        A = (r - mean[g]) / (std[g] + ADV_EPS)
        A[const[g]] = 0.0
        if zero_groups is not None:
            A[zero_groups[g]] = 0.0
        return A
