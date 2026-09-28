"""verl reward function for the S0 (RaR-Explicit) run with full Phase 1 logging.

NOT TESTED end-to-end (no GPU in the authoring environment). Wire it with
verl's batch reward manager so one call sees the whole step:

    reward_model.reward_manager=batch
    custom_reward_function.path=taj/verl_reward.py
    custom_reward_function.name=compute_score_batch

Each training-batch call = one step. The judge runs Tier 2 on every cell (S0,
the rewards actually used for training) and Tier 1 on every cell (logged only,
"almost free"), then appends per-cell rows to TAJ_LOG_DIR/cells-<step>.parquet.
Per-step timings (rollout/train time) come from verl's own metrics and are
joined later by scripts/collect_step_log.py.
"""
import asyncio
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .judge.vllm_judge import TwoTierJudge

_STATE = {"step": 0, "judge": None}
LOG_DIR = Path(os.environ.get("TAJ_LOG_DIR", "taj_logs"))


def _judge():
    if _STATE["judge"] is None:
        _STATE["judge"] = TwoTierJudge(base_url=os.environ.get("TAJ_JUDGE_URL", "http://localhost:8000/v1"),
                                       model=os.environ.get("TAJ_JUDGE_MODEL", "Qwen/Qwen3-8B"))
    return _STATE["judge"]


async def _run(solution_strs, extra_infos):
    judge = _judge()
    tasks = [judge.judge_answer(e["question"], e["reference_answer"], s, e["rubric"])
             for s, e in zip(solution_strs, extra_infos)]
    return await asyncio.gather(*tasks)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    is_val = any(e.get("split") == "val" for e in extra_infos)
    t0 = time.perf_counter()
    results = asyncio.get_event_loop().run_until_complete(_run(solution_strs, extra_infos))
    judge_time = time.perf_counter() - t0

    scores, rows = [], []
    resp_counter = defaultdict(int)
    for s, e, res in zip(solution_strs, extra_infos, results):
        w = np.array([c["weight"] for c in e["rubric"]], float)
        v = np.array([c.satisfied for c in res["tier2"]], float)
        Z = w[w > 0].sum()
        scores.append(float(v @ w / Z))
        pid = e["index"]
        rid = resp_counter[pid]; resp_counter[pid] += 1
        for k, (c, t1, t2) in enumerate(zip(e["rubric"], res["tier1"], res["tier2"])):
            rows.append(dict(step=_STATE["step"], prompt_id=pid, response_id=rid, criterion_id=k,
                             weight=c["weight"], category=c["category"],
                             tier1_p_yes=t1.p_yes, tier2_satisfied=t2.satisfied,
                             tier2_prefill_tokens=t2.prefill_tokens,
                             tier2_cached_tokens=t2.cached_tokens,
                             tier2_decode_tokens=t2.decode_tokens,
                             tier2_latency_ms=t2.latency_ms, tier1_latency_ms=t1.latency_ms,
                             response_length_tokens=len(s) // 4,  # replaced by collect script
                             criterion_tokens=c.get("n_tokens", 0)))
    if not is_val:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(LOG_DIR / f"cells-{_STATE['step']:05d}.parquet", index=False)
        pd.DataFrame([dict(step=_STATE["step"], judge_time_s=judge_time)]).to_parquet(
            LOG_DIR / f"judge-{_STATE['step']:05d}.parquet", index=False)
        _STATE["step"] += 1
    return scores
