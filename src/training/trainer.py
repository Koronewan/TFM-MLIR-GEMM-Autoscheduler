from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path

from actions.search_space import SearchSpace
from environment.env import TrainingEnvironment
from training.problems import (
    load_baselines,
    load_problem_sizes,
    load_scheduler_config,
    resolve_project_path,
)
from utilities.cuda_execution_backend import CudaExecutionBackend
from utilities.evaluation_db import EvaluationDB
from utilities.logging import configure_logging
from utilities.reward_evaluator import BASELINE_SOURCE_CUBLAS, CudaRewardEvaluator

log = logging.getLogger(__name__)


def train_scheduler(config_path: str | Path = "config/config.json") -> Path:
    # Import Dynamo before SB3/TensorBoard can load TensorFlow first.
    import torch._dynamo  # noqa: F401
    import torch.nn as nn
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker

    config = load_scheduler_config(config_path)
    configure_logging(config.logging)

    data_path = resolve_project_path(config.training.data_path)
    train_problems = load_problem_sizes(data_path)
    log.info("Loaded %d train problems", len(train_problems))
    baseline_tflops_by_problem = (
        load_baselines(data_path, config.reward.baseline_data_key)
        if config.reward.baseline_source == BASELINE_SOURCE_CUBLAS
        else None
    )

    db_path = resolve_project_path(config.training.tensorboard_log) / "evaluations.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_db = EvaluationDB(str(db_path))
    backend_context = (
        nullcontext(None)
        if config.runtime.training.isolated_worker
        else CudaExecutionBackend()
    )

    with backend_context as backend:
        reward_evaluator = CudaRewardEvaluator(
            backend,
            runtime_config=config.runtime.training,
            baseline_tflops_by_problem=baseline_tflops_by_problem,
            db=evaluation_db,
            experiment_name=config.training.model_name,
        )
        try:
            environment = ActionMasker(
                TrainingEnvironment(
                    backend=backend,
                    problem_sizes=train_problems,
                    reward_evaluator=reward_evaluator,
                    search_space=SearchSpace(),
                ),
                lambda env: env.get_action_masks(),
            )
            environment.reset(seed=config.training.seed)

            log.info(
                "Training MaskablePPO with %d problems, total_timesteps=%d",
                len(train_problems),
                config.training.total_timesteps,
            )
            policy_kwargs = dict(
                activation_fn=nn.ReLU, net_arch=dict(pi=[256, 256], vf=[256, 256])
            )

            model = MaskablePPO(
                config.training.policy,
                environment,
                policy_kwargs=policy_kwargs,
                learning_rate=config.training.learning_rate,
                n_steps=config.training.n_steps,
                batch_size=config.training.batch_size,
                n_epochs=config.training.n_epochs,
                gamma=config.training.gamma,
                gae_lambda=config.training.gae_lambda,
                clip_range=config.training.clip_range,
                ent_coef=config.training.ent_coef,
                vf_coef=config.training.vf_coef,
                max_grad_norm=config.training.max_grad_norm,
                tensorboard_log=str(
                    resolve_project_path(config.training.tensorboard_log)
                ),
                seed=config.training.seed,
                device="cpu",
                verbose=config.training.verbose,
            )
            model.learn(
                total_timesteps=config.training.total_timesteps,
                log_interval=config.training.log_interval,
                progress_bar=False,
            )
        finally:
            reward_evaluator.close()
            evaluation_db.close()
            log.info("Evaluation log saved to %s", db_path)

    output_dir = resolve_project_path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / config.training.model_name
    model.save(str(model_path))
    log.info("Saved trained model to %s", model_path)
    return model_path
