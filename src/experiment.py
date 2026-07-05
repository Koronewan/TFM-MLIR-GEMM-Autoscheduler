from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training import resolve_project_path, train_scheduler

log = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_PATH = "config/experiments.json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_experiment(
    experiment_name: str | None = None,
    experiments_path: str | Path = DEFAULT_EXPERIMENTS_PATH,
) -> Path:
    manifest_path = resolve_project_path(experiments_path)
    manifest = _load_json(manifest_path)
    selected_name, experiment = _select_experiment(manifest, experiment_name)

    output_root = resolve_project_path(manifest.get("output_dir", "experiments"))
    run_id = _build_run_id(selected_name)
    run_dir = _create_run_dir(output_root, run_id)

    base_config_path = resolve_project_path(
        experiment.get("base_config", manifest.get("base_config", "config/config.json"))
    )
    resolved_config = _deep_merge(
        _load_json(base_config_path), experiment.get("config_overrides", {})
    )
    _apply_run_paths(resolved_config, run_dir)

    resolved_config_path = run_dir / "config.json"
    results_path = run_dir / "evaluation.json"
    report_path = run_dir / "report.md"

    test_data_path = resolve_project_path(
        experiment.get(
            "test_data_path",
            manifest.get(
                "test_data_path",
                resolved_config.get("evaluation", {}).get("data_path")
                or resolved_config["training"]["data_path"],
            ),
        )
    )
    resolved_config.setdefault("evaluation", {})["data_path"] = _relative_to_project(
        test_data_path
    )
    _write_json(resolved_config_path, resolved_config)

    oracle_db_dir = experiment.get("oracle_db_dir", manifest.get("oracle_db_dir"))
    resolved_oracle_db_dir = resolve_project_path(oracle_db_dir) if oracle_db_dir else None

    git_metadata = _collect_git_metadata()
    started_at = datetime.now(timezone.utc)
    run_metadata = {
        "experiment": selected_name,
        "title": experiment.get("title", selected_name),
        "run_id": run_dir.name,
        "run_dir": _relative_to_project(run_dir),
        "manifest_path": _relative_to_project(manifest_path),
        "base_config_path": _relative_to_project(base_config_path),
        "config_path": _relative_to_project(resolved_config_path),
        "results_path": _relative_to_project(results_path),
        "test_data_path": _relative_to_project(test_data_path),
        "oracle_db_dir": _relative_to_project(resolved_oracle_db_dir)
        if resolved_oracle_db_dir
        else "n/a",
        "started_at": _format_timestamp(started_at),
        "completed_at": "n/a",
        "command": " ".join(shlex.quote(part) for part in sys.argv),
    }
    _write_report(
        report_path=report_path,
        run_metadata=run_metadata,
        experiment=experiment,
        git_metadata=git_metadata,
        resolved_config=resolved_config,
        results=None,
        model_path=None,
        status="running",
        duration_seconds=None,
    )

    started_timer = time.monotonic()
    model_path: Path | None = None
    results: dict[str, Any] | None = None
    try:
        log.info("Running experiment %s in %s", selected_name, run_dir)
        model_path = train_scheduler(resolved_config_path)
        results = _evaluate_scheduler_in_clean_process(
            model_path,
            resolved_config_path,
            results_path,
            resolved_oracle_db_dir,
            test_data_path,
        )
    except Exception as exc:
        run_metadata["completed_at"] = _format_timestamp(datetime.now(timezone.utc))
        run_metadata["error"] = repr(exc)
        _write_report(
            report_path=report_path,
            run_metadata=run_metadata,
            experiment=experiment,
            git_metadata=git_metadata,
            resolved_config=resolved_config,
            results=results,
            model_path=model_path,
            status="failed",
            duration_seconds=time.monotonic() - started_timer,
        )
        raise

    run_metadata["completed_at"] = _format_timestamp(datetime.now(timezone.utc))
    _write_report(
        report_path=report_path,
        run_metadata=run_metadata,
        experiment=experiment,
        git_metadata=git_metadata,
        resolved_config=resolved_config,
        results=results,
        model_path=model_path,
        status="completed",
        duration_seconds=time.monotonic() - started_timer,
    )
    return report_path


def _evaluate_scheduler_in_clean_process(
    model_path: Path,
    config_path: Path,
    output_path: Path,
    oracle_db_dir: Path | None,
    test_data_path: Path,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "training" / "evaluator.py"),
        str(model_path),
        "--config",
        str(config_path),
        "--output",
        str(output_path),
        "--test-data-path",
        str(test_data_path),
    ]
    if oracle_db_dir is not None:
        command.extend(["--oracle-db-dir", str(oracle_db_dir)])

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=_evaluation_subprocess_env(),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(_format_process_failure(result))
    if not output_path.exists():
        raise RuntimeError(
            f"Evaluation process finished successfully but did not write {output_path}"
        )
    return _load_json(output_path)


def _evaluation_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return env


def _format_process_failure(result: subprocess.CompletedProcess[str]) -> str:
    stdout = _tail_lines(result.stdout.strip()) or "<empty>"
    stderr = _tail_lines(result.stderr.strip()) or "<empty>"
    return (
        f"Evaluation process exited with code {result.returncode}\n"
        f"stdout:\n{stdout}\n"
        f"stderr:\n{stderr}"
    )


def _tail_lines(value: str, max_lines: int = 120) -> str:
    lines = value.splitlines()
    if len(lines) <= max_lines:
        return value
    return "\n".join(lines[-max_lines:])


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _select_experiment(
    manifest: dict[str, Any], requested_name: str | None
) -> tuple[str, dict[str, Any]]:
    experiments = manifest.get("experiments", {})
    if not experiments:
        raise ValueError("No experiments are defined in the experiment manifest")

    selected_name = requested_name or manifest.get("default_experiment")
    if not selected_name:
        if len(experiments) == 1:
            selected_name = next(iter(experiments))
        else:
            available_names = ", ".join(sorted(experiments))
            raise ValueError(f"Choose an experiment: {available_names}")

    if selected_name not in experiments:
        available_names = ", ".join(sorted(experiments))
        raise ValueError(
            f"Unknown experiment '{selected_name}'. Available experiments: {available_names}"
        )
    return selected_name, experiments[selected_name]


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _apply_run_paths(config: dict[str, Any], run_dir: Path) -> None:
    training_config = config.setdefault("training", {})
    training_config["output_dir"] = _relative_to_project(run_dir / "models")
    training_config["tensorboard_log"] = _relative_to_project(run_dir / "tensorboard")

    evaluation_config = config.setdefault("evaluation", {})
    evaluation_config["output_dir"] = _relative_to_project(run_dir)


def _build_run_id(experiment_name: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}-{_slugify(experiment_name)}"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "experiment"


def _create_run_dir(output_root: Path, run_id: str) -> Path:
    runs_dir = output_root / "runs"
    for attempt in range(100):
        suffix = "" if attempt == 0 else f"-{attempt:02d}"
        run_dir = runs_dir / f"{run_id}{suffix}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a unique run directory for {run_id}")


def _collect_git_metadata() -> dict[str, str]:
    commit = _run_git("rev-parse", "HEAD")
    short_commit = _run_git("rev-parse", "--short", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git("status", "--short")
    return {
        "commit": commit or "unknown",
        "short_commit": short_commit or "unknown",
        "branch": branch or "unknown",
        "dirty": "yes" if status else "no",
        "status": status or "clean",
    }


def _run_git(*args: str) -> str:
    result = subprocess.run(
        ("git", *args),
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def _write_report(
    report_path: Path,
    run_metadata: dict[str, str],
    experiment: dict[str, Any],
    git_metadata: dict[str, str],
    resolved_config: dict[str, Any],
    results: dict[str, Any] | None,
    model_path: Path | None,
    status: str,
    duration_seconds: float | None,
) -> None:
    report = [
        f"# Experiment: {run_metadata['title']}",
        "",
        "## Status",
        "",
        f"- Status: {status}",
        f"- Run id: `{run_metadata['run_id']}`",
        f"- Started: {run_metadata['started_at']}",
        f"- Completed: {run_metadata['completed_at']}",
        f"- Duration: {_format_duration(duration_seconds)}",
        f"- Model: `{_relative_to_project(model_path) if model_path else 'pending'}`",
        f"- Resolved config: `{run_metadata['config_path']}`",
        f"- Results JSON: `{run_metadata['results_path']}`",
        f"- Evaluation data: `{run_metadata['test_data_path']}`",
        f"- Oracle DB dir: `{run_metadata['oracle_db_dir']}`",
        "",
        "## Goal",
        "",
        experiment.get("description", "TODO: describe the goal of this experiment."),
        "",
        "## Hypothesis",
        "",
        experiment.get("hypothesis", "TODO: write the expected outcome before running."),
        "",
        "## Results",
        "",
        *_render_results(results),
        "",
        "## Conclusions",
        "",
        "TODO: write the interpretation after reviewing the metrics and schedules.",
        "",
        "## Follow-up",
        "",
        "TODO: list next changes, risks, or experiments.",
        "",
        "## Reproducibility",
        "",
        f"- Command: `{run_metadata['command']}`",
        f"- Git branch: `{git_metadata['branch']}`",
        f"- Git commit: `{git_metadata['commit']}`",
        f"- Uncommitted changes: {git_metadata['dirty']}",
        f"- Manifest: `{run_metadata['manifest_path']}`",
        f"- Base config: `{run_metadata['base_config_path']}`",
        "",
        "Git status:",
        "",
        "```text",
        git_metadata["status"],
        "```",
        "",
        "Training config:",
        "",
        "```json",
        json.dumps(resolved_config.get("training", {}), indent=2),
        "```",
    ]

    if status == "failed" and run_metadata.get("error"):
        report.extend(
            [
                "",
                "## Failure",
                "",
                "```text",
                run_metadata["error"],
                "```",
            ]
        )

    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")


def _render_results(results: dict[str, Any] | None) -> list[str]:
    if results is None:
        return ["Pending. This section is filled automatically after evaluation finishes."]

    lines = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Test problems | {results['n_test_problems']} |",
        f"| Failures | {results['failure_count']} |",
        f"| Geomean speedup vs baseline | {_format_ratio(results.get('gmean_speedup_vs_baseline'))} |",
        f"| Geomean speedup vs cuBLAS | {_format_ratio(results.get('gmean_speedup_vs_cublas'))} |",
        f"| Geomean speedup vs oracle best | {_format_ratio(results.get('gmean_speedup_vs_oracle_best'))} |",
        f"| Geomean DB speedup vs oracle best | {_format_ratio(results.get('gmean_db_speedup_vs_oracle_best'))} |",
        "",
    ]
    problem_rows = results.get("problem_results", [])
    if not problem_rows:
        return lines

    lines.extend(
        [
            "All evaluated test problems:",
            "",
            "| Problem | Status | TFLOPS | DB TFLOPS | Baseline | cuBLAS | Oracle | DB/Oracle | Oracle rank | Schedule |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in problem_rows:
        lines.append(
            "| "
            f"{row['m']}x{row['n']}x{row['k']} | "
            f"{'OK' if row['compile_success'] else 'FAIL'} | "
            f"{_format_float(row.get('tflops'))} | "
            f"{_format_float(row.get('db_tflops'))} | "
            f"{_format_ratio(row.get('speedup_vs_baseline'))} | "
            f"{_format_ratio(row.get('speedup_vs_cublas'))} | "
            f"{_format_ratio(row.get('speedup_vs_oracle_best'))} | "
            f"{_format_ratio(row.get('db_speedup_vs_oracle_best'))} | "
            f"{_format_oracle_rank(row.get('oracle_ranking'))} | "
            f"{_format_schedule(row.get('chosen_schedule'))} |"
        )
    return lines


def _format_schedule(schedule: dict[str, Any] | None) -> str:
    if not schedule:
        return "n/a"
    return (
        f"cta=({schedule.get('cta_m')},{schedule.get('cta_n')},{schedule.get('cta_k')}), "
        f"warps=({schedule.get('warps_m')},{schedule.get('warps_n')}), "
        f"smem={schedule.get('use_shared_memory')}"
    )


def _format_oracle_rank(oracle_ranking: dict[str, Any] | None) -> str:
    if not oracle_ranking:
        return "n/a"
    return (
        f"{oracle_ranking['rank']}/{oracle_ranking['total_compiled']} "
        f"(top {oracle_ranking['top_pct']:.2f}%)"
    )


def _format_ratio(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4f}x"


def _format_float(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def _format_duration(duration_seconds: float | None) -> str:
    if duration_seconds is None:
        return "pending"
    minutes, seconds = divmod(int(duration_seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _format_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S UTC")


def _relative_to_project(path: Path | None) -> str:
    if path is None:
        return "n/a"
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a named training and evaluation experiment"
    )
    parser.add_argument(
        "experiment",
        nargs="?",
        default=None,
        help="Experiment name from config/experiments.json",
    )
    parser.add_argument(
        "--experiments",
        default=DEFAULT_EXPERIMENTS_PATH,
        help="Path to the experiment manifest",
    )
    args = parser.parse_args()

    report_path = run_experiment(args.experiment, args.experiments)
    print(f"Experiment report saved to {_relative_to_project(report_path)}")


if __name__ == "__main__":
    main()
