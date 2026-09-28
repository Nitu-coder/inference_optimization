"""Log schemas (plan Section 5.1).

`criterion_tokens` is one column beyond the plan's list: it lets replay split
each cell's prefill into the shared answer prefix (paid once per answer) and
the criterion-specific suffix (paid per cell).
"""

CELL_COLUMNS = [
    "step", "prompt_id", "response_id", "criterion_id", "weight", "category",
    "tier1_p_yes", "tier2_satisfied",
    "tier2_prefill_tokens", "tier2_cached_tokens", "tier2_decode_tokens",
    "tier2_latency_ms", "tier1_latency_ms", "response_length_tokens",
    "criterion_tokens",
]

STEP_COLUMNS = [
    "step", "rollout_time_s", "judge_time_s", "train_time_s",
    "total_step_time_s", "judge_gpu_seconds",
]

CATEGORIES = ["Essential", "Important", "Optional", "Pitfall"]
