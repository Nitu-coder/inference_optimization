"""Judging strategies replayed on logged verdicts (plan Sections 3.2 and 3.5).

Every strategy returns a `Decision`: which cells go to Tier 2, and which groups
are declared zero-variance (advantages forced to 0). Cells not sent to Tier 2
use the Tier-1 verdict s_hat = 1[q >= 0.5].
"""
from dataclasses import dataclass, field

import numpy as np

from .step import StepData


@dataclass
class Decision:
    tier2: np.ndarray                       # bool per cell
    zero_groups: np.ndarray                 # bool per group
    q: np.ndarray                           # calibrated P(yes) used for s_hat
    extra: dict = field(default_factory=dict)

    def verdicts(self, sd: StepData):
        s_hat = (self.q >= 0.5).astype(float)
        return np.where(self.tier2, sd.y, s_hat)


def _topk_mask(score, k, eligible=None):
    mask = np.zeros(len(score), dtype=bool)
    if k <= 0:
        return mask
    s = score.astype(float).copy()
    if eligible is not None:
        s[~eligible] = -np.inf
    k = min(k, int(np.isfinite(s).sum()))
    if k <= 0:
        return mask
    idx = np.argpartition(-s, k - 1)[:k]
    mask[idx] = True
    return mask


# ---------------------------------------------------------------- baselines
def s0(sd, q, beta, rng, **_):
    return Decision(np.ones(sd.n_cells, bool), np.zeros(sd.n_groups, bool), q)


def s_cheap(sd, q, beta, rng, **_):
    return Decision(np.zeros(sd.n_cells, bool), np.zeros(sd.n_groups, bool), q)


def s_rand(sd, q, beta, rng, **_):
    B = int(round(beta * sd.n_cells))
    mask = np.zeros(sd.n_cells, bool)
    mask[rng.choice(sd.n_cells, size=B, replace=False)] = True
    return Decision(mask, np.zeros(sd.n_groups, bool), q)


def s_unc(sd, q, beta, rng, **_):
    """Top-beta cells by uncertainty u = min(q, 1-q) only."""
    u = np.minimum(q, 1 - q)
    B = int(round(beta * sd.n_cells))
    return Decision(_topk_mask(u + 1e-12 * rng.random(len(u)), B),
                    np.zeros(sd.n_groups, bool), q)


def s_bound(sd, q, beta, rng, **_):
    """Version-1 worst-case bound (plan Section 3.0). Judges criteria (whole
    columns of the group) in descending |w| order until every answer's
    advantage sign is certified for all completions of the unknown cells.
    Ignores beta: its spend is whatever the bound needs."""
    tier2 = np.zeros(sd.n_cells, bool)
    for g in range(sd.n_groups):
        cells = np.flatnonzero(sd.gid == g)
        ans = sd.aid[cells]
        ans_u, a_idx = np.unique(ans, return_inverse=True)
        G = len(ans_u)
        K = len(cells) // G
        W = sd.w[cells].reshape(G, K)[0]
        Y = sd.y[cells].reshape(G, K)
        Z = sd.Z[g]
        judged = np.zeros(K, bool)
        for k in np.argsort(-np.abs(W), kind="stable"):
            rest = ~judged
            known = (Y[:, judged] @ W[judged]) / Z
            lo = known + W[rest & (W < 0)].sum() / Z
            hi = known + W[rest & (W > 0)].sum() / Z
            d_lo = (1 - 1 / G) * lo - (hi.sum() - hi) / G
            d_hi = (1 - 1 / G) * hi - (lo.sum() - lo) / G
            if np.all((d_lo > 0) | (d_hi < 0)):
                break
            judged[k] = True
        tier2[cells] = np.tile(judged, G)
    return Decision(tier2, np.zeros(sd.n_groups, bool), q)


# ---------------------------------------------------------------------- TAJ
def taj(sd, q, beta, rng, *, screening=True, use_impact=True,
        tau_zero=0.15, sigma_min=0.05, audit_frac=0.05, **_):
    """Two-tier Advantage-aware Judging (plan Section 3.2).

    Audit groups (all cells to Tier 2) are drawn from the same budget B, so
    TAJ is never given more Tier-2 calls than the baselines.
    """
    n = sd.n_cells
    B = int(round(beta * n))
    u = np.minimum(q, 1 - q)
    s_hat = (q >= 0.5).astype(float)

    r_hat = sd.rewards(s_hat)
    _, std_hat = sd.group_std(r_hat)
    g_of_ans = sd.ans_gid
    mean_hat = np.bincount(g_of_ans, r_hat) / sd.group_size
    all_equal = np.bincount(g_of_ans, np.abs(r_hat - mean_hat[g_of_ans]) > 1e-12) == 0
    max_u = np.zeros(sd.n_groups)
    np.maximum.at(max_u, sd.gid, u)
    zero = (all_equal & (max_u < tau_zero)) if screening else np.zeros(sd.n_groups, bool)

    # audit: random groups judged fully by Tier 2 (counts against B)
    tier2 = np.zeros(n, bool)
    audit = np.zeros(sd.n_groups, bool)
    if audit_frac > 0 and B > 0:
        n_audit = int(round(audit_frac * sd.n_groups))
        cand = rng.permutation(sd.n_groups)
        for g in cand[:n_audit]:
            size = (sd.gid == g).sum()
            if tier2.sum() + size > B:
                break
            audit[g] = True
            tier2 |= sd.gid == g
    zero &= ~audit

    sigma = np.maximum(std_hat, sigma_min)
    impact = np.abs(sd.w) / (sd.Z[sd.gid] * sigma[sd.gid]) if use_impact else np.ones(n)
    voi = u * impact + 1e-12 * rng.random(n)
    eligible = ~zero[sd.gid] & ~tier2
    tier2 |= _topk_mask(voi, B - int(tier2.sum()), eligible)
    return Decision(tier2, zero, q, {"audit_groups": audit})


METHODS = {
    "S0": (s0, {}),
    "S_cheap": (s_cheap, {}),
    "S_rand": (s_rand, {}),
    "S_unc": (s_unc, {}),
    "S_bound": (s_bound, {}),
    "TAJ": (taj, {}),
    # ablations
    "TAJ-no-impact": (taj, {"use_impact": False}),      # = S_unc + screening + audit
    "TAJ-no-screen": (taj, {"screening": False}),
    "TAJ-no-audit": (taj, {"audit_frac": 0.0}),
    "TAJ-no-cal": (taj, {}),  # same algorithm on raw Tier-1 p (see CALIBRATED)
}

# Methods that use calibrated Tier-1 probabilities and therefore pay the
# Tier-2 warm-up. S_cheap / S_rand / S_bound / TAJ-no-cal use raw p.
CALIBRATED = {"S_unc", "TAJ", "TAJ-no-impact", "TAJ-no-screen", "TAJ-no-audit"}
BETA_FREE = {"S0", "S_cheap", "S_bound"}
