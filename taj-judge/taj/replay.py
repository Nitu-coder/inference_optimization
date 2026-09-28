"""Phase 1 offline replay (plan Section 5.2) and metrics 1-8 (Section 5.3)."""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from .calibration import CategoryCalibrator
from .cost import CostModel
from .methods import BETA_FREE, CALIBRATED, METHODS, s0
from .step import StepData

SIGN_TOL = 1e-9


def _sign(x):
    return np.where(np.abs(x) < SIGN_TOL, 0, np.sign(x))


def _group_spearman(sd, r_ref, r):
    """Mean within-group Spearman of rewards (== of advantages, since GRPO is
    monotone within a group). Groups where S0 is constant are skipped; a
    method that is constant where S0 is not scores 0 for that group."""
    rhos = []
    for g in range(sd.n_groups):
        m = sd.ans_gid == g
        a, b = r_ref[m], r[m]
        if np.ptp(a) < 1e-12:
            continue
        if np.ptp(b) < 1e-12:
            rhos.append(0.0)
            continue
        rhos.append(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return float(np.mean(rhos)) if rhos else np.nan, len(rhos)


class _Config:
    def __init__(self, name, beta, seed, cal_kwargs):
        self.name, self.beta = name, beta
        self.fn, self.kw = METHODS[name]
        self.calibrated = name in CALIBRATED
        self.cal = CategoryCalibrator(**cal_kwargs)
        self.buf = defaultdict(list)
        self.rng = np.random.default_rng(seed)


def replay(cells: pd.DataFrame, cost: CostModel, methods, betas, *, warmup=20,
           refit_every=20, max_labels=300_000, seed=0, eval_from=None,
           cal_kwargs=None, verbose=True):
    """Replay every (method, beta) on the S0 logs.

    Returns a per-(method, beta, step) DataFrame. Calibrated methods run Tier 2
    on every cell for the first `warmup` steps (paid in cost); metrics are
    reported from `eval_from` (default: warmup) so all methods are compared on
    the same steps.
    """
    cal_kwargs = cal_kwargs or {}
    configs = []
    for i, m in enumerate(methods):
        for j, b in enumerate([None] if m in BETA_FREE else betas):
            configs.append(_Config(m, b, seed * 1000 + i * 50 + j, cal_kwargs))

    steps = sorted(cells.step.unique())
    eval_from = warmup if eval_from is None else eval_from
    rows = []
    for t, (step, df) in enumerate(cells.groupby("step", sort=True)):
        sd = StepData.from_frame(df)
        r0 = sd.rewards(sd.y)
        A0 = sd.advantages(r0)
        s0_cost = sum(cost.tier2(sd.prefix_uncached, sd.crit_tokens, sd.decode_tokens,
                                 sd.aid, np.ones(sd.n_cells, bool)))
        t1_cost = cost.tier1(sd.prefix_uncached, sd.crit_tokens)
        p_raw = np.clip(sd.p1, 1e-3, 1 - 1e-3)
        for c in configs:
            warm = c.calibrated and t < warmup
            if c.name == "S0" or warm:
                dec = s0(sd, p_raw, c.beta, c.rng)
            else:
                q = c.cal.transform(p_raw, sd.cat) if c.calibrated else p_raw
                dec = c.fn(sd, q, c.beta, c.rng, **c.kw)
            v = dec.verdicts(sd)
            r = sd.rewards(v)
            A = sd.advantages(r, dec.zero_groups)
            pfx, crit, dcd = cost.tier2(sd.prefix_uncached, sd.crit_tokens, sd.decode_tokens,
                                        sd.aid, dec.tier2)
            uses_t1 = c.name != "S0"
            t1 = t1_cost if uses_t1 else 0.0
            m_cost = pfx + crit + dcd + t1              # conservative: no Tier1->Tier2 cache reuse
            m_cost_shared = (crit + dcd + t1) if uses_t1 else m_cost

            if c.calibrated:
                sel = dec.tier2
                c.buf["p"].append(p_raw[sel]); c.buf["y"].append(sd.y[sel])
                c.buf["cat"].append(sd.cat[sel])
                if (t + 1) >= warmup and ((t + 1) - warmup) % refit_every == 0:
                    P = np.concatenate(c.buf["p"])[-max_labels:]
                    Y = np.concatenate(c.buf["y"])[-max_labels:]
                    C = np.concatenate(c.buf["cat"])[-max_labels:]
                    c.buf = defaultdict(list, p=[P], y=[Y], cat=[C])
                    c.cal.fit(P, Y, C)

            s_ref, s_m = _sign(A0), _sign(A)
            informative = s_ref != 0
            rho, n_rho = _group_spearman(sd, r0, r)
            rows.append(dict(
                method=c.name, beta=c.beta, step=step, t=t, evaluated=t >= eval_from,
                warmup=warm, tier2_frac=dec.tier2.mean(),
                cost=m_cost, cost_shared=m_cost_shared, cost_s0=s0_cost, cost_tier1=t1,
                sign_agree=(s_ref == s_m).mean(),
                sign_agree_informative=(s_ref[informative] == s_m[informative]).mean()
                if informative.any() else np.nan,
                spearman=rho, n_rho_groups=n_rho,
                adv_mae=np.abs(A - A0).mean(),
                zero_groups_declared=dec.zero_groups.mean(),
            ))
        if verbose and (t % 10 == 0 or t == len(steps) - 1):
            print(f"  replayed step {t + 1}/{len(steps)}", flush=True)
    return pd.DataFrame(rows)


def summarize(per_step: pd.DataFrame, total_steps=300, warmup=20) -> pd.DataFrame:
    """Phase 1 table: metrics 5-8 per (method, beta), on evaluated steps.

    judge_gpu_s_saved          conservative cost, evaluated (post-warm-up) steps
    judge_gpu_s_saved_shared   same, if Tier 2 reuses Tier 1's prefix cache
    judge_gpu_s_saved_300      conservative, amortising the warm-up over a
                               `total_steps` run (plan: 300 steps, 20 warm-up)
    """
    ev = per_step[per_step.evaluated]
    key = ["method", "beta"]
    agg = ev.groupby(key, dropna=False).agg(
        tier2_frac=("tier2_frac", "mean"),
        cost=("cost", "sum"), cost_shared=("cost_shared", "sum"), cost_s0=("cost_s0", "sum"),
        sign_agree=("sign_agree", "mean"),
        sign_agree_informative=("sign_agree_informative", "mean"),
        spearman=("spearman", "mean"), adv_mae=("adv_mae", "mean"),
        zero_groups_declared=("zero_groups_declared", "mean"),
    ).reset_index()
    agg["judge_gpu_s_saved"] = 1 - agg.cost / agg.cost_s0
    agg["judge_gpu_s_saved_shared"] = 1 - agg.cost_shared / agg.cost_s0
    # warm-up steps: calibrated methods pay Tier 1 + full Tier 2 (ratio to S0 from the log)
    wu = per_step[per_step.warmup].groupby(key, dropna=False).apply(
        lambda d: (d.cost / d.cost_s0).mean(), include_groups=False).rename("warm_ratio")
    agg = agg.merge(wu.reset_index(), on=key, how="left")
    agg["warm_ratio"] = agg.warm_ratio.fillna(1 - agg.judge_gpu_s_saved)
    ratio = (warmup * agg.warm_ratio + (total_steps - warmup) * (1 - agg.judge_gpu_s_saved)) / total_steps
    agg["judge_gpu_s_saved_300"] = 1 - ratio
    return agg.drop(columns=["cost", "cost_shared", "cost_s0", "warm_ratio"])


# ----------------------------------------------------------- waste metrics
def waste_metrics(cells: pd.DataFrame, steps: pd.DataFrame, cost: CostModel):
    """Metrics 1-4 from the S0 logs, plus W2 (non-discriminating criteria)."""
    per_step = []
    pre_tot = dec_tot = 0.0
    for step, df in cells.groupby("step", sort=True):
        sd = StepData.from_frame(df)
        r0 = sd.rewards(sd.y)
        mean = np.bincount(sd.ans_gid, r0) / sd.group_size
        zv = np.bincount(sd.ans_gid, np.abs(r0 - mean[sd.ans_gid]) > 1e-12) == 0
        # W2: criterion columns that every answer passes, or every answer fails
        key = sd.gid * 100_000 + sd.crit_id
        _, inv = np.unique(key, return_inverse=True)
        col_mean = np.bincount(inv, sd.y) / np.bincount(inv)
        nondisc = np.isin(col_mean, [0.0, 1.0]).mean()
        pfx, crit, dec = cost.tier2(sd.prefix_uncached, sd.crit_tokens, sd.decode_tokens,
                                    sd.aid, np.ones(sd.n_cells, bool))
        pre_tot += pfx + crit; dec_tot += dec
        per_step.append(dict(step=step, zero_variance_groups=zv.mean(),
                             non_discriminating_criteria=nondisc))
    per_step = pd.DataFrame(per_step).merge(steps, on="step", how="left")
    per_step["judge_share"] = per_step.judge_time_s / per_step.total_step_time_s

    cat_rows = []
    for cat, d in cells.groupby("category"):
        p, y = d.tier1_p_yes.to_numpy(), d.tier2_satisfied.to_numpy()
        bins = np.clip((p * 10).astype(int), 0, 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
                  for b in range(10) if (bins == b).any())
        cat_rows.append(dict(category=cat, n_cells=len(d), tier2_yes_rate=y.mean(),
                             tier1_tier2_agreement=((p >= 0.5) == (y == 1)).mean(),
                             tier1_auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                             tier1_ece=ece))
    p, y = cells.tier1_p_yes.to_numpy(), cells.tier2_satisfied.to_numpy()
    cat_rows.append(dict(category="ALL", n_cells=len(cells), tier2_yes_rate=y.mean(),
                         tier1_tier2_agreement=((p >= 0.5) == (y == 1)).mean(),
                         tier1_auc=roc_auc_score(y, p), tier1_ece=np.nan))
    summary = dict(
        zero_variance_groups_mean=per_step.zero_variance_groups.mean(),
        non_discriminating_criteria_mean=per_step.non_discriminating_criteria.mean(),
        judge_share_mean=per_step.judge_share.mean(),
        judge_prefill_share=pre_tot / (pre_tot + dec_tot),
        judge_decode_share=dec_tot / (pre_tot + dec_tot),
    )
    return summary, per_step, pd.DataFrame(cat_rows)


# ------------------------------------------------------------- go / no-go
def go_no_go(table: pd.DataFrame, judge_share: float):
    """Plan Section 7."""
    def row(m, b=None):
        d = table[table.method == m]
        if b is not None:
            d = d[np.isclose(d.beta.astype(float), b)]
        return d.iloc[0] if len(d) else None

    cheap = row("S_cheap")
    taj = table[(table.method == "TAJ") & (table.beta <= 0.3 + 1e-9)].sort_values("beta")
    unc = table[table.method == "S_unc"].sort_values("beta")

    c1 = judge_share >= 0.25
    c2 = cheap.sign_agree < 0.93
    ok = taj[(taj.sign_agree >= 0.97) & (taj.spearman >= 0.93) & (taj.judge_gpu_s_saved >= 0.50)]
    c3 = len(ok) > 0
    best = ok.iloc[0] if c3 else (taj.iloc[-1] if len(taj) else None)

    c4, c4_detail = False, "no TAJ row"
    if best is not None:
        u = row("S_unc", float(best.beta))
        gap = (best.sign_agree - u.sign_agree) * 100
        # budget S_unc needs to match TAJ's sign agreement (linear interpolation)
        need = np.interp(best.sign_agree, unc.sign_agree.to_numpy(), unc.beta.to_numpy(float),
                         right=np.inf) if unc.sign_agree.is_monotonic_increasing else np.nan
        less = 1 - float(best.beta) / need if np.isfinite(need) and need > 0 else np.nan
        c4 = gap >= 2.0 or (np.isfinite(less) and less >= 0.30)
        c4_detail = (f"beta={best.beta:.2f}: TAJ {best.sign_agree:.4f} vs S_unc {u.sign_agree:.4f} "
                     f"(+{gap:.2f} pts); S_unc needs beta~{need:.3f} to match "
                     f"({'n/a' if not np.isfinite(less) else f'{less:.0%}'} less budget for TAJ)")

    no_go = judge_share < 0.15 or cheap.sign_agree >= 0.97
    if c1 and c2 and c3 and c4:
        verdict = "GO"
    elif no_go or not c3:
        verdict = "NO-GO"
    else:
        verdict = "MAYBE"
    return dict(
        verdict=verdict,
        criteria={
            "judge_share>=25%": dict(pass_=bool(c1), value=float(judge_share)),
            "S_cheap_sign_agree<93%": dict(pass_=bool(c2), value=float(cheap.sign_agree)),
            "TAJ@beta<=0.3: sign>=97%, rho>=0.93, saved>=50%": dict(
                pass_=bool(c3),
                value=None if best is None else dict(
                    beta=float(best.beta), sign_agree=float(best.sign_agree),
                    spearman=float(best.spearman), saved=float(best.judge_gpu_s_saved))),
            "TAJ beats S_unc by >=2pts or >=30% less budget": dict(pass_=bool(c4), value=c4_detail),
        },
        no_go_triggers={"judge_share<15%": bool(judge_share < 0.15),
                        "S_cheap_sign_agree>=97%": bool(cheap.sign_agree >= 0.97)},
    )
