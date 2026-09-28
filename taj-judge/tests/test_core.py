import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taj.calibration import CategoryCalibrator  # noqa: E402
from taj.methods import s0, s_bound, s_cheap, s_unc, taj  # noqa: E402
from taj.replay import go_no_go, replay, summarize  # noqa: E402
from taj.cost import CostModel  # noqa: E402
from taj.rewards import grpo_advantages, group_rewards  # noqa: E402
from taj.simulate import SimConfig, simulate  # noqa: E402
from taj.step import StepData  # noqa: E402


def _step(seed=0, steps=1):
    cells, stepdf = simulate(SimConfig(n_steps=steps, prompts_per_step=12, n_prompts=50, seed=seed))
    return cells, stepdf


def test_rewards_match_plan_formula():
    w = np.array([5, 4, 3, 5, 1, -2.0])
    v = np.array([[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 1, 0]], float)
    r = group_rewards(v, w)
    assert np.allclose(r, np.array([16, 0, 9]) / 18)
    A = grpo_advantages(r)
    assert np.isclose(A.mean(), 0) and np.sign(A).tolist() == [1, -1, 1]
    assert np.all(grpo_advantages(np.ones(4)) == 0)


def test_stepdata_matches_scalar_reference():
    cells, _ = _step()
    sd = StepData.from_frame(cells)
    r = sd.rewards(sd.y)
    A = sd.advantages(r)
    df = cells.sort_values(["prompt_id", "response_id", "criterion_id"])
    for g, (pid, d) in enumerate(df.groupby("prompt_id", sort=False)):
        V = d.pivot(index="response_id", columns="criterion_id", values="tier2_satisfied").to_numpy(float)
        w = d[d.response_id == 0].sort_values("criterion_id").weight.to_numpy()
        ref = grpo_advantages(group_rewards(V, w))
        assert np.allclose(A[sd.ans_gid == g], ref)


def test_s0_exact_and_s_cheap_uses_tier1():
    cells, _ = _step()
    sd = StepData.from_frame(cells)
    rng = np.random.default_rng(0)
    assert np.array_equal(s0(sd, sd.p1, None, rng).verdicts(sd), sd.y)
    assert np.array_equal(s_cheap(sd, sd.p1, None, rng).verdicts(sd), (sd.p1 >= 0.5).astype(float))


def test_budget_respected():
    cells, _ = _step()
    sd = StepData.from_frame(cells)
    rng = np.random.default_rng(0)
    for beta in (0.1, 0.3):
        B = round(beta * sd.n_cells)
        assert s_unc(sd, sd.p1, beta, rng).tier2.sum() == B
        assert taj(sd, sd.p1, beta, rng).tier2.sum() <= B


def test_bound_is_sound_and_plan_example():
    """Whatever S_bound skips, its advantage signs must equal S0's."""
    cells, _ = _step(seed=3)
    sd = StepData.from_frame(cells)
    rng = np.random.default_rng(0)
    for q in (sd.p1, 1 - sd.p1):   # any fill-in of unjudged cells
        d = s_bound(sd, q, None, rng)
        A = sd.advantages(sd.rewards(d.verdicts(sd)))
        A0 = sd.advantages(sd.rewards(sd.y))
        assert np.array_equal(np.sign(np.round(A, 9)), np.sign(np.round(A0, 9)))
    # Plan 3.0: G=8, 10 unknown points => needs |d| > 8.75 (in points) to certify
    G, U = 8, 10
    assert np.isclose((G - 1) / G * U, 8.75)


def test_calibrator_monotone():
    rng = np.random.default_rng(0)
    p = rng.random(5000); y = (rng.random(5000) < p ** 2).astype(int)
    cat = np.array(["Essential"] * 5000)
    q = CategoryCalibrator().fit(p, y, cat).transform(np.linspace(0, 1, 50), np.array(["Essential"] * 50))
    assert np.all(np.diff(q) >= -1e-12)


def test_replay_end_to_end():
    cells, steps = simulate(SimConfig(n_steps=4, prompts_per_step=12, n_prompts=50))
    ps = replay(cells, CostModel(), ["S0", "S_cheap", "S_rand", "S_unc", "TAJ"], [0.2, 0.5],
                warmup=1, refit_every=1, verbose=False)
    t = summarize(ps, warmup=1)
    s0row = t[t.method == "S0"].iloc[0]
    assert s0row.sign_agree == 1 and s0row.judge_gpu_s_saved == 0
    assert set(go_no_go(t, 0.3)) >= {"verdict", "criteria"}
