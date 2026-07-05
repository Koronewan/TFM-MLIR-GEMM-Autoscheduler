from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from environment.env import ProblemSize
from utilities.config import Config, SchedulerConfig

log = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_scheduler_config(config_path: str | Path) -> SchedulerConfig:
    resolved_config_path = resolve_project_path(config_path)
    if resolved_config_path.exists():
        return Config.load(resolved_config_path)
    return Config.configure(SchedulerConfig())


def load_problem_sizes(data_path: Path) -> list[ProblemSize]:
    raw_problem_data = json.loads(data_path.read_text(encoding="utf-8"))
    raw_problem_sizes = extract_problem_list(raw_problem_data)
    problem_sizes = [
        parse_problem_size(raw_problem_size) for raw_problem_size in raw_problem_sizes
    ]
    if not problem_sizes:
        raise ValueError(f"No training problems found in {data_path}")
    log.info("Loaded %d training problems from %s", len(problem_sizes), data_path)
    return problem_sizes


def load_baselines(
    data_path: Path, baseline_key: str = "teraflops_per_second_cublas_f16_alpha1_beta1"
) -> dict[tuple[int, int, int], float]:
    raw_problem_data = json.loads(data_path.read_text(encoding="utf-8"))
    raw_problem_sizes = extract_problem_list(raw_problem_data)
    baselines: dict[tuple[int, int, int], float] = {}
    for raw_problem_size in raw_problem_sizes:
        if not isinstance(raw_problem_size, dict):
            continue
        tflops = raw_problem_size.get(baseline_key)
        if tflops is None:
            continue
        try:
            key = (
                required_dimension(raw_problem_size, "M"),
                required_dimension(raw_problem_size, "N"),
                required_dimension(raw_problem_size, "K"),
            )
            baselines[key] = float(tflops)
        except (ValueError, KeyError):
            continue
    log.info(
        "Loaded %d baseline entries (%s) from %s",
        len(baselines),
        baseline_key,
        data_path,
    )
    return baselines


def extract_problem_list(raw_problem_data: Any) -> list[Any]:
    if isinstance(raw_problem_data, list):
        return raw_problem_data
    if isinstance(raw_problem_data, dict):
        for key in ("problems", "train", "training", "data"):
            if isinstance(raw_problem_data.get(key), list):
                return raw_problem_data[key]
    raise ValueError("Training data must be a list or contain a problem list")


def parse_problem_size(raw_problem_size: Any) -> ProblemSize:
    if isinstance(raw_problem_size, dict):
        return (
            required_dimension(raw_problem_size, "M"),
            required_dimension(raw_problem_size, "N"),
            required_dimension(raw_problem_size, "K"),
        )
    m_size, n_size, k_size = raw_problem_size
    return int(m_size), int(n_size), int(k_size)


def required_dimension(raw_problem_size: dict[str, Any], dimension_name: str) -> int:
    for key in (
        dimension_name,
        dimension_name.lower(),
        f"{dimension_name.lower()}_dimension",
    ):
        if key in raw_problem_size:
            return int(raw_problem_size[key])
    raise ValueError(f"Problem size is missing {dimension_name}: {raw_problem_size}")


def resolve_project_path(path: str | Path) -> Path:
    candidate_path = Path(path)
    if candidate_path.is_absolute():
        return candidate_path
    return PROJECT_ROOT / candidate_path
