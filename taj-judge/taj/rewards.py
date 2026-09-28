"""Rubric rewards and GRPO advantages (plan Section 2.3)."""
import numpy as np

# RaR-Explicit categorical weights (plan Section 0.1). Pitfalls are phrased
# positively ("the response avoids X"), so satisfied = good and w > 0.
RAR_CATEGORY_WEIGHTS = {"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9}
ADV_EPS = 1e-6


def normalizer(w):
    """Z = sum of positive weights (constant for the whole group)."""
    w = np.asarray(w, dtype=float)
    return w[w > 0].sum()


def group_rewards(verdicts, w):
    """verdicts: (G, K) in {0,1}; w: (K,). Returns r: (G,)."""
    return verdicts @ w / normalizer(w)


def grpo_advantages(r, ddof=1):
    """A = (r - mean) / (std + eps). ddof=1 matches verl's torch.std default."""
    r = np.asarray(r, dtype=float)
    if len(r) < 2 or np.allclose(r, r[0]):
        return np.zeros_like(r)
    return (r - r.mean()) / (r.std(ddof=ddof) + ADV_EPS)
