"""Synthetic S0 logs in the exact Phase 1 schema (plan Section 5.1).

THIS IS NOT EXPERIMENTAL DATA. It exists to test the replay pipeline end to
end before the GPU run, and to show how the methods behave under explicit,
stated assumptions. Every number produced from it depends on the parameters
below, which are guesses.

Generative model (per cell = answer i, criterion k of prompt p):
  theta_i = skill(step) - difficulty_p + N(0, sd_answer)   answer quality
  f_i     ~ N(0, 1)                                         shared "final answer right" factor
  m_ik    = a_k * (theta_i + rho_k * f_i - b_k) + N(0, sd_ambig)   latent margin
  tier2   = 1[m_ik + gold_noise*Logistic(0,1) > 0]                   gold verdict (S0)
  tier1   = sigmoid(kappa_cat * (m_ik + N(0, sd_t1_cat)) + bias_cat)
Tier 1 sees a noisy version of the same margin, so it is uncertain exactly
where the gold judge is likely to be borderline; kappa/bias make it
miscalibrated per category so calibration has something to fix.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cost import CostModel
from .rewards import RAR_CATEGORY_WEIGHTS
from .schema import CATEGORIES

TIER1_LEVELS = {  # extra Tier-1 noise on the margin, per category
    # cell-level Tier1/Tier2 agreement is roughly weak ~81%, medium ~88%, strong ~91%
    "strong": {"Essential": 0.15, "Important": 0.25, "Optional": 0.3, "Pitfall": 0.35},
    "medium": {"Essential": 0.8, "Important": 1.0, "Optional": 1.15, "Pitfall": 1.3},
    "weak":   {"Essential": 2.0, "Important": 2.4, "Optional": 2.7, "Pitfall": 3.0},
}


@dataclass
class SimConfig:
    n_steps: int = 60
    prompts_per_step: int = 96
    group_size: int = 16
    n_prompts: int = 4000
    k_range: tuple = (5, 12)
    cat_probs: tuple = (0.30, 0.35, 0.20, 0.15)
    skill_start: float = -0.2
    skill_end: float = 0.8
    sd_prompt: float = 1.3
    sd_answer: float = 0.7
    sd_ambig: float = 0.8
    gold_noise: float = 0.5
    tier1_level: str = "medium"
    kappa: dict = field(default_factory=lambda: {"Essential": 0.8, "Important": 0.7,
                                                 "Optional": 0.6, "Pitfall": 0.7})
    bias: dict = field(default_factory=lambda: {"Essential": 0.2, "Important": 0.3,
                                                "Optional": 0.5, "Pitfall": 0.6})
    n_policy_gpus: int = 4
    n_judge_gpus: int = 4
    seed: int = 0


def _prompt_bank(cfg, rng):
    bank = []
    for p in range(cfg.n_prompts):
        K = rng.integers(cfg.k_range[0], cfg.k_range[1] + 1)
        cats = rng.choice(CATEGORIES, size=K, p=cfg.cat_probs)
        cat_shift = {"Essential": 0.0, "Important": 0.3, "Optional": 0.6, "Pitfall": -1.0}
        b = np.array([cat_shift[c] for c in cats]) + rng.normal(0, 0.8, K)
        a = rng.uniform(1.0, 3.0, K)
        rho = np.where(cats == "Essential", rng.uniform(0.5, 1.5, K), rng.uniform(0, 0.6, K))
        bank.append(dict(
            K=K, cats=cats, w=np.array([RAR_CATEGORY_WEIGHTS[c] for c in cats]),
            a=a, b=b, rho=rho, difficulty=rng.normal(0, cfg.sd_prompt),
            q_tokens=int(np.clip(rng.normal(230, 70), 60, 600)),
            crit_tokens=np.clip(rng.normal(28, 9, K), 8, 80).astype(int)))
    return bank


def simulate(cfg: SimConfig, cost: CostModel = None):
    """Returns (cells, steps) DataFrames in the Phase 1 schema."""
    cost = cost or CostModel()
    rng = np.random.default_rng(cfg.seed)
    bank = _prompt_bank(cfg, rng)
    noise_t1 = TIER1_LEVELS[cfg.tier1_level]
    G = cfg.group_size
    cell_frames, step_rows = [], []
    for step in range(cfg.n_steps):
        skill = cfg.skill_start + (cfg.skill_end - cfg.skill_start) * step / max(cfg.n_steps - 1, 1)
        prompts = rng.choice(cfg.n_prompts, size=cfg.prompts_per_step, replace=False)
        cols = {k: [] for k in ["prompt_id", "response_id", "criterion_id", "weight", "category",
                                "tier1_p_yes", "tier2_satisfied", "tier2_prefill_tokens",
                                "tier2_cached_tokens", "tier2_decode_tokens", "tier2_latency_ms",
                                "tier1_latency_ms", "response_length_tokens", "criterion_tokens"]}
        max_len = 0
        for pid in prompts:
            P = bank[pid]
            K = P["K"]
            theta = skill - P["difficulty"] + rng.normal(0, cfg.sd_answer, G)
            f = rng.normal(0, 1, G)
            m = P["a"] * (theta[:, None] + P["rho"] * f[:, None] - P["b"]) + rng.normal(0, cfg.sd_ambig, (G, K))
            y = (m + cfg.gold_noise * rng.logistic(0, 1, (G, K)) > 0).astype(int)
            kap = np.array([cfg.kappa[c] for c in P["cats"]])
            bia = np.array([cfg.bias[c] for c in P["cats"]])
            sd1 = np.array([noise_t1[c] for c in P["cats"]])
            p1 = 1 / (1 + np.exp(-(kap * (m + rng.normal(0, 1, (G, K)) * sd1) + bia)))
            resp_len = np.clip(rng.lognormal(np.log(550), 0.5, G), 40, 3584).astype(int)
            max_len = max(max_len, resp_len.max())
            decode = np.clip(40 + 216 * np.exp(-np.abs(m) / 2.5) + rng.normal(0, 30, (G, K)), 20, 256).astype(int) + 12
            for i in range(G):
                prefix = P["q_tokens"] + resp_len[i]
                cached = np.full(K, prefix)
                cached[0] = P["q_tokens"] if i > 0 else 0  # question/reference cached across answers
                prefill = prefix + P["crit_tokens"]
                lat2 = 1000 * (cost.c_prefill * (prefill - cached) + cost.c_decode * decode[i]) * 64  # ~64 concurrent seqs/GPU
                lat1 = 1000 * (cost.c_prefill * (P["crit_tokens"] + 8) + cost.c_decode) * 64 + np.r_[1000 * cost.c_prefill * prefix * 64, np.zeros(K - 1)]
                cols["prompt_id"] += [int(pid)] * K
                cols["response_id"] += [i] * K
                cols["criterion_id"] += list(range(K))
                cols["weight"] += list(P["w"])
                cols["category"] += list(P["cats"])
                cols["tier1_p_yes"] += list(p1[i])
                cols["tier2_satisfied"] += list(y[i])
                cols["tier2_prefill_tokens"] += list(prefill)
                cols["tier2_cached_tokens"] += list(cached)
                cols["tier2_decode_tokens"] += list(decode[i])
                cols["tier2_latency_ms"] += list(lat2)
                cols["tier1_latency_ms"] += list(lat1)
                cols["response_length_tokens"] += [int(resp_len[i])] * K
                cols["criterion_tokens"] += list(P["crit_tokens"])
        df = pd.DataFrame(cols)
        df.insert(0, "step", step)
        cell_frames.append(df)
        unc = (df.tier2_prefill_tokens - df.tier2_cached_tokens).sum()
        judge_gpu_s = (cost.c_prefill * unc + cost.c_decode * df.tier2_decode_tokens.sum()) * rng.uniform(0.95, 1.1)
        judge_time = judge_gpu_s / cfg.n_judge_gpus / 0.85  # 85% judge utilisation
        # rollout: 1536 sequences, decode-bound, long tail set by the longest answer
        rollout_time = 1536 * 550 * 2.2e-4 / cfg.n_policy_gpus + max_len * 0.035
        train_time = rng.uniform(70, 95)
        step_rows.append(dict(step=step, rollout_time_s=rollout_time, judge_time_s=judge_time,
                              train_time_s=train_time,
                              total_step_time_s=rollout_time + judge_time + train_time,
                              judge_gpu_seconds=judge_gpu_s))
    return pd.concat(cell_frames, ignore_index=True), pd.DataFrame(step_rows)
