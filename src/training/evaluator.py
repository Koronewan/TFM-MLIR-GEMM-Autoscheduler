from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from actions.search_space import SearchSpace
from environment.env import ProblemSize, TrainingEnvironment
from training.problems import (
    load_baselines,
    load_problem_sizes,
    load_scheduler_config,
    resolve_project_path,
)
from utilities.cuda_execution_backend import CudaExecutionBackend
from utilities.logging import configure_logging
from utilities.reward_evaluator import BASELINE_SOURCE_CUBLAS, CudaRewardEvaluator

log = logging.getLogger(__name__)
SCHEDULE_KEY_FIELDS = (
    "cta_m",
    "cta_n",
    "cta_k",
    "warps_m",
    "warps_n",
    "use_shared_memory",
)


def evaluate_scheduler(
    model_path: str | Path,
    config_path: str | Path = "config/config.json",
    output_path: str | Path | None = None,
    oracle_db_dir: str | Path | None = None,
    test_data_path: str | Path | None = None,
) -> dict[str, Any]:
    # Import Dynamo before SB3/TensorBoard can load TensorFlow first.
    import torch._dynamo  # noqa: F401
    from sb3_contrib import MaskablePPO

    config = load_scheduler_config(config_path)
    configure_logging(config.logging)

    resolved_test_data_path = resolve_project_path(
        test_data_path or config.evaluation.data_path
    )
    test_problems = load_problem_sizes(resolved_test_data_path)
    cublas_baselines = load_baselines(
        resolved_test_data_path, config.reward.baseline_data_key
    )
    reward_baselines = (
        cublas_baselines
        if config.reward.baseline_source == BASELINE_SOURCE_CUBLAS
        else None
    )
    model = MaskablePPO.load(str(model_path), device="cpu")

    with CudaExecutionBackend() as backend:
        reward_evaluator = CudaRewardEvaluator(
            backend,
            runtime_config=config.runtime.test,
            baseline_tflops_by_problem=reward_baselines,
        )
        results = run_test(
            model,
            backend,
            test_problems,
            reward_evaluator,
            cublas_baselines=cublas_baselines,
        )

    oracle_dir = (
        resolve_project_path(oracle_db_dir)
        if oracle_db_dir
        else resolve_project_path("oracle_db_sweep")
    )
    if oracle_dir.is_dir():
        append_oracle_results(results, oracle_dir)

    if output_path is not None:
        resolved_output_path = resolve_project_path(output_path)
        resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_output_path.write_text(json.dumps(results, indent=2) + "\n")
        log.info("Evaluation results saved to %s", resolved_output_path)

    log_results(results)
    return results


def run_test(
    model: Any,
    backend: Any,
    test_problems: list[ProblemSize],
    reward_evaluator: CudaRewardEvaluator,
    cublas_baselines: dict[tuple[int, int, int], float] | None = None,
) -> dict[str, Any]:
    from sb3_contrib.common.wrappers import ActionMasker

    test_env = ActionMasker(
        TrainingEnvironment(
            backend=backend,
            problem_sizes=test_problems,
            reward_evaluator=reward_evaluator,
            search_space=SearchSpace(),
        ),
        lambda env: env.get_action_masks(),
    )

    problem_results: list[dict[str, Any]] = []
    for problem_index in range(len(test_problems)):
        obs, _ = test_env.reset(options={"problem_index": problem_index})
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(
                obs, deterministic=True, action_masks=test_env.action_masks()
            )
            obs, _, terminated, truncated, _ = test_env.step(action)

        chosen_schedule = test_env.env.schedule
        result = reward_evaluator.last_result
        m, n, k = test_problems[problem_index]
        tflops = result.tflops if result else None
        standard_baseline = result.baseline_tflops if result else None
        cublas_tflops = (cublas_baselines or {}).get((m, n, k))
        problem_results.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "compile_success": result.compile_success if result else False,
                "tflops": tflops,
                "runtime_ms": result.runtime_ms if result else None,
                "baseline_tflops": standard_baseline,
                "speedup_vs_baseline": tflops / standard_baseline
                if (tflops and standard_baseline)
                else None,
                "cublas_tflops": cublas_tflops,
                "speedup_vs_cublas": tflops / cublas_tflops
                if (tflops and cublas_tflops)
                else None,
                "reward": result.reward if result else reward_evaluator.failure_penalty,
                "chosen_schedule": {
                    "cta_m": chosen_schedule.cta_m if chosen_schedule else None,
                    "cta_n": chosen_schedule.cta_n if chosen_schedule else None,
                    "cta_k": chosen_schedule.cta_k if chosen_schedule else None,
                    "warps_m": chosen_schedule.warps_m if chosen_schedule else None,
                    "warps_n": chosen_schedule.warps_n if chosen_schedule else None,
                    "use_shared_memory": chosen_schedule.use_shared_memory
                    if chosen_schedule
                    else None,
                },
            }
        )

    successful_results = [
        result
        for result in problem_results
        if result["speedup_vs_baseline"] is not None
    ]
    speedups = [result["speedup_vs_baseline"] for result in successful_results]
    cublas_speedups = [
        result["speedup_vs_cublas"]
        for result in successful_results
        if result["speedup_vs_cublas"] is not None
    ]

    return {
        "n_test_problems": len(test_problems),
        "failure_count": len(problem_results) - len(successful_results),
        "gmean_speedup_vs_baseline": geometric_mean(speedups),
        "gmean_speedup_vs_cublas": geometric_mean(cublas_speedups)
        if cublas_speedups
        else None,
        "problem_results": problem_results,
    }


def append_oracle_results(results: dict[str, Any], oracle_db_dir: Path) -> None:
    oracle_best = load_oracle_best(oracle_db_dir)
    oracle_rankings = load_oracle_rankings(oracle_db_dir)
    for problem_result in results["problem_results"]:
        key = (problem_result["m"], problem_result["n"], problem_result["k"])
        oracle_best_result = oracle_best.get(key)
        problem_result["oracle_best_tflops"] = (
            oracle_best_result["tflops"] if oracle_best_result else None
        )
        problem_result["oracle_best_config"] = oracle_best_result
        problem_result["speedup_vs_oracle_best"] = (
            problem_result["tflops"] / oracle_best_result["tflops"]
            if (
                problem_result["tflops"]
                and oracle_best_result
                and oracle_best_result["tflops"]
            )
            else None
        )
        problem_result["oracle_ranking"] = find_oracle_rank(
            problem_result.get("chosen_schedule"), oracle_rankings.get(key, [])
        )
        db_tflops = (
            problem_result["oracle_ranking"]["tflops"]
            if problem_result["oracle_ranking"]
            else None
        )
        problem_result["db_tflops"] = db_tflops
        problem_result["db_speedup_vs_oracle_best"] = (
            db_tflops / oracle_best_result["tflops"]
            if db_tflops and oracle_best_result and oracle_best_result["tflops"]
            else None
        )

    oracle_speedups = [
        problem_result["speedup_vs_oracle_best"]
        for problem_result in results["problem_results"]
        if problem_result.get("speedup_vs_oracle_best") is not None
    ]
    results["gmean_speedup_vs_oracle_best"] = (
        geometric_mean(oracle_speedups) if oracle_speedups else None
    )
    db_oracle_speedups = [
        problem_result["db_speedup_vs_oracle_best"]
        for problem_result in results["problem_results"]
        if problem_result.get("db_speedup_vs_oracle_best") is not None
    ]
    results["gmean_db_speedup_vs_oracle_best"] = (
        geometric_mean(db_oracle_speedups) if db_oracle_speedups else None
    )


def load_oracle_best(oracle_db_dir: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
    best_results: dict[tuple[int, int, int], dict[str, Any]] = {}
    for db_path in sorted(oracle_db_dir.glob("sweep_*.db")):
        connection = sqlite3.connect(db_path)
        row = connection.execute(
            "SELECT problem_m, problem_n, problem_k, cta_m, cta_n, cta_k, "
            "warps_m, warps_n, use_shared_memory, tflops, runtime_ms "
            "FROM sweep WHERE compile_success=1 "
            "AND validation_passed=1 AND tflops IS NOT NULL "
            "ORDER BY tflops DESC LIMIT 1"
        ).fetchone()
        connection.close()
        if row:
            key = (row[0], row[1], row[2])
            best_results[key] = {
                "cta_m": row[3],
                "cta_n": row[4],
                "cta_k": row[5],
                "warps_m": row[6],
                "warps_n": row[7],
                "use_shared_memory": row[8],
                "tflops": row[9],
                "runtime_ms": row[10],
            }
    return best_results


def load_oracle_rankings(
    oracle_db_dir: Path,
) -> dict[tuple[int, int, int], list[dict[str, Any]]]:
    rankings: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for db_path in sorted(oracle_db_dir.glob("sweep_*.db")):
        connection = sqlite3.connect(db_path)
        rows = connection.execute(
            "SELECT problem_m, problem_n, problem_k, cta_m, cta_n, cta_k, "
            "warps_m, warps_n, use_shared_memory, tflops "
            "FROM sweep WHERE compile_success=1 "
            "AND validation_passed=1 AND tflops IS NOT NULL "
            "ORDER BY tflops DESC"
        ).fetchall()
        connection.close()
        for row in rows:
            key = (row[0], row[1], row[2])
            rankings.setdefault(key, []).append(
                {
                    "cta_m": row[3],
                    "cta_n": row[4],
                    "cta_k": row[5],
                    "warps_m": row[6],
                    "warps_n": row[7],
                    "use_shared_memory": row[8],
                    "tflops": row[9],
                }
            )
    return rankings


def find_oracle_rank(
    chosen_schedule: dict[str, Any] | None,
    ranked_schedules: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if chosen_schedule is None:
        return None
    for zero_based_rank, ranked_schedule in enumerate(ranked_schedules):
        if all(
            ranked_schedule[field] == chosen_schedule.get(field)
            for field in SCHEDULE_KEY_FIELDS
        ):
            rank = zero_based_rank + 1
            total_compiled = len(ranked_schedules)
            return {
                "rank": rank,
                "total_compiled": total_compiled,
                "top_pct": round(rank / total_compiled * 100, 2),
                "beats_pct": round((total_compiled - rank) / total_compiled * 100, 2),
                "tflops": ranked_schedule["tflops"],
            }
    return None


def geometric_mean(values: list[float]) -> float:
    return float(np.exp(np.mean(np.log(values)))) if values else 0.0


def log_results(results: dict[str, Any]) -> None:
    log.info(
        "Test: n=%d failures=%d gmean_speedup_vs_baseline=%.4fx gmean_speedup_vs_cublas=%s gmean_speedup_vs_oracle=%s gmean_db_speedup_vs_oracle=%s",
        results["n_test_problems"],
        results["failure_count"],
        results["gmean_speedup_vs_baseline"],
        f"{results['gmean_speedup_vs_cublas']:.4f}x"
        if results["gmean_speedup_vs_cublas"]
        else "n/a",
        f"{results['gmean_speedup_vs_oracle_best']:.4f}x"
        if results.get("gmean_speedup_vs_oracle_best")
        else "n/a",
        f"{results['gmean_db_speedup_vs_oracle_best']:.4f}x"
        if results.get("gmean_db_speedup_vs_oracle_best")
        else "n/a",
    )
    for problem_result in results["problem_results"]:
        oracle_ranking = problem_result.get("oracle_ranking")
        log.info(
            "  M=%-5d N=%-5d K=%-5d | %s | %.2f TFLOPS | db %.2f TFLOPS | std_baseline %.2f (x%.3f) | cuBLAS %.2f (x%.3f) | oracle_best %.2f (eval x%.3f, db x%.3f) | rank %s/%s (top %.1f%%)",
            problem_result["m"],
            problem_result["n"],
            problem_result["k"],
            "OK  " if problem_result["compile_success"] else "FAIL",
            problem_result["tflops"] or 0.0,
            problem_result.get("db_tflops") or 0.0,
            problem_result["baseline_tflops"] or 0.0,
            problem_result["speedup_vs_baseline"] or 0.0,
            problem_result["cublas_tflops"] or 0.0,
            problem_result["speedup_vs_cublas"] or 0.0,
            problem_result.get("oracle_best_tflops") or 0.0,
            problem_result.get("speedup_vs_oracle_best") or 0.0,
            problem_result.get("db_speedup_vs_oracle_best") or 0.0,
            oracle_ranking["rank"] if oracle_ranking else "n/a",
            oracle_ranking["total_compiled"] if oracle_ranking else "n/a",
            oracle_ranking["top_pct"] if oracle_ranking else float("nan"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained scheduler model")
    parser.add_argument("model_path", help="Path to the trained model zip")
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Scheduler config path",
    )
    parser.add_argument("--output", default=None, help="Where to write evaluation JSON")
    parser.add_argument(
        "--oracle-db-dir",
        default=None,
        help="Directory with oracle sweep SQLite databases",
    )
    parser.add_argument(
        "--test-data-path",
        default=None,
        help="Evaluation problem JSON path",
    )
    args = parser.parse_args()

    evaluate_scheduler(
        args.model_path,
        args.config,
        output_path=args.output,
        oracle_db_dir=args.oracle_db_dir,
        test_data_path=args.test_data_path,
    )


if __name__ == "__main__":
    main()
