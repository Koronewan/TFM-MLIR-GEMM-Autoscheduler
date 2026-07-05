from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RuntimeConfig:
    module_name: str = "main_kernel"
    warmup_runs: int = 5
    benchmark_runs: int = 10
    timeout_ms: float = 1000.0
    compile_timeout_s: float = 3.0
    baseline_compile_timeout_s: float = 10.0
    baseline_schedules: tuple[tuple[int, int, int, int, int, int], ...] = (
        (64, 64, 32, 1, 2, 2),
    )
    isolated_worker: bool = False
    worker_restart_interval: int = 0


def _training_runtime_defaults() -> RuntimeConfig:
    return RuntimeConfig(
        warmup_runs=2,
        benchmark_runs=5,
        isolated_worker=True,
        worker_restart_interval=1024,
    )


def _test_runtime_defaults() -> RuntimeConfig:
    return RuntimeConfig(warmup_runs=10, benchmark_runs=50)


@dataclass(frozen=True)
class RuntimeProfilesConfig:
    training: RuntimeConfig = field(default_factory=_training_runtime_defaults)
    test: RuntimeConfig = field(default_factory=_test_runtime_defaults)


@dataclass(frozen=True)
class TrainingConfig:
    total_timesteps: int = 50_000
    tensorboard_log: str = "runs/ppo_training"
    output_dir: str = "models"
    model_name: str = "maskable_ppo_scheduler"
    data_path: str = "data/train.json"
    policy: str = "MlpPolicy"
    seed: int = 0
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    device: str = "cpu"
    verbose: int = 1
    log_interval: int = 10


@dataclass(frozen=True)
class RewardConfig:
    failure_penalty: float = -1.0
    baseline_source: str = "configured_schedules"
    baseline_data_key: str = "teraflops_per_second_cublas_f16_alpha1_beta1"
    metadata_reward_enabled: bool = False
    wave_quantization_bonus_threshold: float = 0.8
    wave_quantization_bonus: float = 0.05
    local_memory_penalty_per_kib: float = 0.02


@dataclass(frozen=True)
class EvaluationConfig:
    output_dir: str = "experiments/evaluations"
    data_path: str = "data/data_generated_with_baselines.json"
    random_samples_per_problem: int = 8
    random_seed: int = 0
    compile_kernel: bool = True
    legacy_safe_random_search: bool = True
    baseline_default_tflops: float = 1.0
    compare_baselines: tuple[str, ...] = ("cublas", "triton")


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    third_party_level: str = "WARNING"
    quiet_loggers: tuple[str, ...] = (
        "asyncio",
        "matplotlib",
        "mlir",
        "numba",
        "PIL",
        "torch",
        "transformations",
    )


@dataclass(frozen=True)
class ObservationConfig:
    max_dimension: int = 8192
    include_arithmetic_intensity: bool = False
    include_shared_memory_availability: bool = False
    max_arithmetic_intensity: float = 4096.0


@dataclass(frozen=True)
class GPUConfig:
    max_shared_memory_per_block: int = 100 * 1024  # 100 KB
    nvvm_chip: str = "sm_120"
    nvvm_features: str = "+ptx87"


def _runtime_config_from_dict(
    raw_profile: dict[str, Any],
    defaults: RuntimeConfig,
    shared_values: dict[str, Any],
) -> RuntimeConfig:
    values = asdict(defaults)
    values.update(shared_values)
    values.update(raw_profile or {})
    values["baseline_schedules"] = _baseline_schedules_from_raw(
        values["baseline_schedules"]
    )
    return RuntimeConfig(**values)


def _baseline_schedules_from_raw(
    raw_schedules: Any,
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    if not raw_schedules:
        raise ValueError("runtime.baseline_schedules must include at least one schedule")

    baseline_schedules = []
    for index, raw_schedule in enumerate(raw_schedules):
        schedule_params = tuple(int(value) for value in raw_schedule)
        if len(schedule_params) != 6:
            raise ValueError(
                "runtime.baseline_schedules entries must have 6 values "
                f"(entry {index} has {len(schedule_params)})"
            )
        baseline_schedules.append(schedule_params)

    return tuple(baseline_schedules)


def _runtime_profiles_from_dict(raw_runtime: dict[str, Any]) -> RuntimeProfilesConfig:
    raw_runtime = raw_runtime or {}
    default_values = asdict(RuntimeConfig())
    shared_values = {
        name: raw_runtime[name] for name in default_values if name in raw_runtime
    }
    return RuntimeProfilesConfig(
        training=_runtime_config_from_dict(
            raw_runtime.get("training", {}),
            _training_runtime_defaults(),
            shared_values,
        ),
        test=_runtime_config_from_dict(
            raw_runtime.get("test", {}),
            _test_runtime_defaults(),
            shared_values,
        ),
    )


@dataclass(frozen=True)
class SchedulerConfig:
    runtime: RuntimeProfilesConfig = field(default_factory=RuntimeProfilesConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)

    @classmethod
    def from_json(cls, path: Path) -> SchedulerConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SchedulerConfig:
        return cls(
            runtime=_runtime_profiles_from_dict(raw.get("runtime", {})),
            training=TrainingConfig(**raw.get("training", {})),
            reward=RewardConfig(**raw.get("reward", {})),
            evaluation=EvaluationConfig(**raw.get("evaluation", {})),
            logging=LoggingConfig(**raw.get("logging", {})),
            gpu=GPUConfig(**raw.get("gpu", {})),
            observation=ObservationConfig(**raw.get("observation", {})),
        )


class Config:
    _current: SchedulerConfig | None = None

    @classmethod
    def current(cls) -> SchedulerConfig:
        if cls._current is None:
            cls._current = SchedulerConfig()
        return cls._current

    @classmethod
    def configure(cls, config: SchedulerConfig) -> SchedulerConfig:
        cls._current = config
        return cls._current

    @classmethod
    def load(cls, path: Path) -> SchedulerConfig:
        return cls.configure(SchedulerConfig.from_json(path))

    @classmethod
    def reset(cls) -> None:
        cls._current = None
