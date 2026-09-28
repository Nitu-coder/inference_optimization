#!/usr/bin/env bash
# S0 (RaR-Explicit) reproduction with full Phase 1 logging. Plan Section 0.1 / 5.1.
# 8 GPUs: 4 for verl (policy), 4 for the vLLM judge server (see taj/judge/vllm_judge.py).
# NOT TESTED: verify option names against your verl version before launching.
set -euo pipefail
export TAJ_LOG_DIR=${TAJ_LOG_DIR:-logs/s0_seed${SEED:-0}}
export TAJ_JUDGE_URL=${TAJ_JUDGE_URL:-http://localhost:8000/v1}
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=data/rar_science/train.parquet \
  data.val_files=data/rar_science/val.parquet \
  data.train_batch_size=96 \
  data.max_response_length=3584 \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-7B \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
  actor_rollout_ref.rollout.n=16 \
  actor_rollout_ref.rollout.temperature=1.0 \
  reward_model.reward_manager=batch \
  custom_reward_function.path=taj/verl_reward.py \
  custom_reward_function.name=compute_score_batch \
  trainer.n_gpus_per_node=4 trainer.nnodes=1 \
  trainer.total_training_steps=300 \
  trainer.seed=${SEED:-0} \
  trainer.logger='[console,wandb]' "$@"
