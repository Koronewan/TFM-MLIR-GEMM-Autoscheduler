"""
Exhaustive GEMM benchmark: enumerate every schedule that passes masking,
run each on the GPU, validate correctness, and store results in SQLite.

Resumes automatically — already-evaluated schedules are skipped unless
--rerun-existing is provided. CUDA benchmarking runs in short-lived worker
processes so long sweeps do not reuse one CUDA context for thousands of kernels.

Usage:
    python brute_force.py --dims M N K           run a single problem size
    python brute_force.py --all [--data PATH]    run every size in the data file
                                                 (default: data/test.json)

Each problem size gets its own DB named sweep_M<m>_N<n>_K<k>.db in the
current working directory.
"""

import argparse
import copy
import hashlib
import json
import logging
import math
import multiprocessing as mp
import sqlite3
import time
import traceback
from queue import Empty
from datetime import datetime, timezone
from pathlib import Path

import torch

from actions.masking import Masking
from actions.schedule import Schedule
from actions.search_space import SearchSpace
from transformations.planner import Planner
from utilities.config import Config
from utilities.cuda_execution_backend import (
    CudaExecutionBackend,
    KernelMetadata,
    RunParameters,
    extract_ptx,
)
from utilities.gpu_devices import GPUResultValidator, TorchDeviceBuffer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path(__file__).parent.parent / "data" / "test.json"
DEFAULT_WORKER_RESTART_INTERVAL = 256


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def _open_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sweep (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            problem_m         INTEGER,
            problem_n         INTEGER,
            problem_k         INTEGER,
            cta_m             INTEGER,
            cta_n             INTEGER,
            cta_k             INTEGER,
            warps_m           INTEGER,
            warps_n           INTEGER,
            use_shared_memory INTEGER,
            compile_success   INTEGER,
            compile_time_ms   REAL,
            runtime_ms        REAL,
            tflops            REAL,
            validation_passed INTEGER,
            error_msg         TEXT,

            total_ctas        INTEGER,
            wave_quantization REAL,
            threads_per_cta   INTEGER,
            shared_memory_bytes INTEGER,
            shared_memory_percent REAL,

            registers_per_thread INTEGER,
            static_shared_memory_bytes INTEGER,
            local_memory_bytes INTEGER,
            max_threads_per_block INTEGER,
            block_threads INTEGER,
            block_warps INTEGER,
            resident_ctas_per_sm INTEGER,
            theoretical_occupancy REAL,

            timestamp         TEXT,
            schedule_hash     TEXT UNIQUE
        )
    """)
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(sweep)")}
    extra_columns = {
        "compile_time_ms": "REAL",
        "total_ctas": "INTEGER",
        "wave_quantization": "REAL",
        "threads_per_cta": "INTEGER",
        "shared_memory_bytes": "INTEGER",
        "shared_memory_percent": "REAL",
        "registers_per_thread": "INTEGER",
        "static_shared_memory_bytes": "INTEGER",
        "local_memory_bytes": "INTEGER",
        "max_threads_per_block": "INTEGER",
        "block_threads": "INTEGER",
        "block_warps": "INTEGER",
        "resident_ctas_per_sm": "INTEGER",
        "theoretical_occupancy": "REAL",
    }
    for column_name, column_type in extra_columns.items():
        if column_name not in existing_cols:
            conn.execute(f"ALTER TABLE sweep ADD COLUMN {column_name} {column_type}")
    conn.commit()
    return conn


def _schedule_hash(schedule: Schedule) -> str:
    params = {
        "problem_m": schedule.problem_m_size,
        "problem_n": schedule.problem_n_size,
        "problem_k": schedule.problem_k_size,
        "cta_m": schedule.cta_m,
        "cta_n": schedule.cta_n,
        "cta_k": schedule.cta_k,
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "use_shared_memory": schedule.use_shared_memory,
    }
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def _already_evaluated(conn: sqlite3.Connection, h: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM sweep WHERE schedule_hash = ?", (h,)).fetchone()
        is not None
    )


def _total_ctas(schedule: Schedule) -> int | None:
    if None in (
        schedule.problem_m_size,
        schedule.problem_n_size,
        schedule.cta_m,
        schedule.cta_n,
    ):
        return None
    grid_m = math.ceil(schedule.problem_m_size / schedule.cta_m)
    grid_n = math.ceil(schedule.problem_n_size / schedule.cta_n)
    return grid_m * grid_n


def _wave_quantization(
    total_ctas: int | None, capacity_per_wave: int | None
) -> float | None:
    if total_ctas is None or capacity_per_wave is None or capacity_per_wave <= 0:
        return None
    waves = math.ceil(total_ctas / capacity_per_wave)
    return total_ctas / (waves * capacity_per_wave)


def _shared_memory_bytes(schedule: Schedule) -> int | None:
    if None in (
        schedule.cta_m,
        schedule.cta_n,
        schedule.cta_k,
        schedule.use_shared_memory,
    ):
        return None
    if schedule.use_shared_memory == 0:
        return 0
    if schedule.use_shared_memory == 1:
        bytes_per_element = 2
    elif schedule.use_shared_memory == 2:
        bytes_per_element = 4
    else:
        return None
    return (
        schedule.cta_m * schedule.cta_k + schedule.cta_n * schedule.cta_k
    ) * bytes_per_element


def _metadata_value(metadata: KernelMetadata | None, field_name: str):
    if metadata is None:
        return None
    return getattr(metadata, field_name)


def _insert(
    conn: sqlite3.Connection,
    schedule: Schedule,
    h: str,
    compile_success: bool,
    compile_time_ms: float | None,
    runtime_ms: float | None,
    tflops: float | None,
    validation_passed: bool | None,
    error_msg: str | None,
    metadata: KernelMetadata | None = None,
    sm_count: int | None = None,
    replace_existing: bool = False,
) -> None:
    total_ctas = _total_ctas(schedule)
    threads_per_cta = schedule.warps_m * schedule.warps_n * 32
    shared_memory_bytes = _shared_memory_bytes(schedule)
    max_shared_memory = Config.current().gpu.max_shared_memory_per_block
    shared_memory_percent = (
        shared_memory_bytes / max_shared_memory * 100.0
        if shared_memory_bytes is not None and max_shared_memory > 0
        else None
    )
    resident_ctas_per_sm = _metadata_value(metadata, "resident_ctas_per_sm")
    capacity_per_wave = (
        sm_count * resident_ctas_per_sm
        if sm_count is not None and resident_ctas_per_sm is not None
        else None
    )

    if replace_existing:
        conn.execute("DELETE FROM sweep WHERE schedule_hash = ?", (h,))

    conn.execute(
        """
        INSERT OR IGNORE INTO sweep (
            problem_m, problem_n, problem_k,
            cta_m, cta_n, cta_k, warps_m, warps_n, use_shared_memory,
            compile_success, compile_time_ms, runtime_ms, tflops, validation_passed,
            error_msg,
            total_ctas, wave_quantization,
            threads_per_cta, shared_memory_bytes, shared_memory_percent,
            registers_per_thread, static_shared_memory_bytes,
            local_memory_bytes, max_threads_per_block,
            block_threads, block_warps, resident_ctas_per_sm, theoretical_occupancy,
            timestamp, schedule_hash
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            schedule.problem_m_size,
            schedule.problem_n_size,
            schedule.problem_k_size,
            schedule.cta_m,
            schedule.cta_n,
            schedule.cta_k,
            schedule.warps_m,
            schedule.warps_n,
            schedule.use_shared_memory,
            int(compile_success),
            compile_time_ms,
            runtime_ms,
            tflops,
            int(validation_passed) if validation_passed is not None else None,
            error_msg,
            total_ctas,
            _wave_quantization(total_ctas, capacity_per_wave),
            threads_per_cta,
            shared_memory_bytes,
            shared_memory_percent,
            _metadata_value(metadata, "registers_per_thread"),
            _metadata_value(metadata, "static_shared_memory_bytes"),
            _metadata_value(metadata, "local_memory_bytes"),
            _metadata_value(metadata, "max_threads_per_block"),
            _metadata_value(metadata, "block_threads"),
            _metadata_value(metadata, "block_warps"),
            resident_ctas_per_sm,
            _metadata_value(metadata, "theoretical_occupancy"),
            datetime.now(timezone.utc).isoformat(),
            h,
        ),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Schedule enumeration
# ---------------------------------------------------------------------------


def _enumerate_valid_schedules(
    m: int, n: int, k: int, search_space: SearchSpace, masking: Masking
) -> list[Schedule]:
    completed: list[Schedule] = []

    def _recurse(partial: Schedule) -> None:
        if partial.is_complete:
            completed.append(partial)
            return

        param_name = partial.next_decision
        try:
            mask = masking.get_mask(partial)
        except ValueError:
            return

        decision_slice = search_space.action_slice(param_name)
        choices = search_space.options[param_name]

        for local_idx, valid in enumerate(mask[decision_slice]):
            if not valid:
                continue
            child = copy.copy(partial)
            child.add_decision(choices[local_idx])
            _recurse(child)

    base = Schedule()
    base.add_problem_size(m, n, k)
    _recurse(base)
    return completed


# ---------------------------------------------------------------------------
# CUDA worker execution
# ---------------------------------------------------------------------------


def _benchmark_schedule_batch_worker(
    M: int,
    N: int,
    K: int,
    indexed_schedules: list[tuple[int, Schedule]],
    runtime_config,
    result_queue: mp.Queue,
) -> None:
    try:
        planner = Planner()
        d_A = TorchDeviceBuffer(torch.randn(M, K, dtype=torch.float16, device="cuda"))
        d_B = TorchDeviceBuffer(torch.randn(K, N, dtype=torch.float16, device="cuda"))
        d_C = TorchDeviceBuffer(torch.zeros(M, N, dtype=torch.float32, device="cuda"))
        reference = torch.matmul(d_A.tensor.float(), d_B.tensor.float())
        validator = GPUResultValidator()

        def reset_output_buffer() -> None:
            d_C.zero()
            torch.cuda.synchronize()

        with CudaExecutionBackend() as backend:
            for index, schedule in indexed_schedules:
                result_queue.put(("result", _benchmark_schedule(
                    index,
                    schedule,
                    M,
                    N,
                    K,
                    planner,
                    backend,
                    runtime_config,
                    d_A,
                    d_B,
                    d_C,
                    reference,
                    validator,
                    reset_output_buffer,
                )))
        result_queue.put(("done", None))
    except Exception:
        result_queue.put(("fatal", traceback.format_exc()))


def _benchmark_schedule(
    index: int,
    schedule: Schedule,
    M: int,
    N: int,
    K: int,
    planner: Planner,
    backend: CudaExecutionBackend,
    runtime_config,
    d_A: TorchDeviceBuffer,
    d_B: TorchDeviceBuffer,
    d_C: TorchDeviceBuffer,
    reference: torch.Tensor,
    validator: GPUResultValidator,
    reset_output_buffer,
) -> dict:
    h = _schedule_hash(schedule)
    compile_start = time.perf_counter()
    try:
        mlir_str = planner.plan(schedule)
        ptx_code = extract_ptx(mlir_str)
    except Exception as exc:
        return {
            "index": index,
            "schedule": schedule,
            "hash": h,
            "compile_success": False,
            "compile_time_ms": (time.perf_counter() - compile_start) * 1000,
            "runtime_ms": None,
            "tflops": None,
            "validation_passed": None,
            "error_msg": str(exc),
            "metadata": None,
            "sm_count": None,
        }

    compile_ms = (time.perf_counter() - compile_start) * 1000
    if not ptx_code:
        return {
            "index": index,
            "schedule": schedule,
            "hash": h,
            "compile_success": False,
            "compile_time_ms": compile_ms,
            "runtime_ms": None,
            "tflops": None,
            "validation_passed": None,
            "error_msg": "PTX extraction returned empty",
            "metadata": None,
            "sm_count": None,
        }

    grid = (M // schedule.cta_m, N // schedule.cta_n, 1)
    block = (schedule.warps_m * 32, schedule.warps_n, 1)
    params = RunParameters(
        ptx_code=ptx_code,
        grid=grid,
        block=block,
        kernel_args=(
            (d_A.device_ptr, d_B.device_ptr, d_C.device_ptr),
            (None, None, None),
        ),
        kernel_name=runtime_config.module_name,
        warmup_runs=runtime_config.warmup_runs,
        benchmark_runs=runtime_config.benchmark_runs,
        timeout_ms=runtime_config.timeout_ms,
    )

    try:
        reset_output_buffer()
        run_result = backend.run_with_metrics(
            params, M, N, K, reset_fn=reset_output_buffer
        )
        passed = validator.validate(d_C.tensor, reference)
        return {
            "index": index,
            "schedule": schedule,
            "hash": h,
            "compile_success": True,
            "compile_time_ms": compile_ms,
            "runtime_ms": run_result.runtime_ms,
            "tflops": run_result.tflops,
            "validation_passed": passed,
            "error_msg": None,
            "metadata": run_result.metadata,
            "sm_count": backend.sm_count,
        }
    except Exception as exc:
        return {
            "index": index,
            "schedule": schedule,
            "hash": h,
            "compile_success": True,
            "compile_time_ms": compile_ms,
            "runtime_ms": None,
            "tflops": None,
            "validation_passed": None,
            "error_msg": str(exc),
            "metadata": None,
            "sm_count": None,
        }


def _iter_worker_results(process: mp.Process, result_queue: mp.Queue):
    while True:
        try:
            status, payload = result_queue.get(timeout=1.0)
        except Empty:
            if not process.is_alive():
                process.join()
                raise RuntimeError(
                    f"Brute-force CUDA worker exited unexpectedly: {process.exitcode}"
                )
            continue

        if status == "done":
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Brute-force CUDA worker exited unexpectedly: {process.exitcode}"
                )
            return
        if status == "fatal":
            process.join()
            raise RuntimeError(payload)
        yield payload


def _schedule_batches(items: list[tuple[int, Schedule]], batch_size: int):
    if batch_size <= 0:
        batch_size = len(items) or 1
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _db_path_for(m: int, n: int, k: int) -> str:
    return f"sweep_M{m}_N{n}_K{k}.db"


def _load_problem_sizes(data_path: Path) -> list[tuple[int, int, int]]:
    raw = json.loads(data_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {data_path}")
    sizes = []
    for entry in raw:
        sizes.append(
            (
                int(entry.get("m_dimension") or entry["M"]),
                int(entry.get("n_dimension") or entry["N"]),
                int(entry.get("k_dimension") or entry["K"]),
            )
        )
    return sizes


def run_sweep(
    M: int,
    N: int,
    K: int,
    worker_restart_interval: int = DEFAULT_WORKER_RESTART_INTERVAL,
    rerun_existing: bool = False,
) -> None:
    db_path = _db_path_for(M, N, K)
    conn = _open_db(db_path)
    search_space = SearchSpace()
    masking = Masking(search_space)
    runtime_config = Config.current().runtime.test

    schedules = _enumerate_valid_schedules(M, N, K, search_space, masking)
    log.info(
        "Found %d valid schedule combinations for M=%d N=%d K=%d",
        len(schedules),
        M,
        N,
        K,
    )

    pending_schedules = [
        (index, schedule)
        for index, schedule in enumerate(schedules)
        if rerun_existing or not _already_evaluated(conn, _schedule_hash(schedule))
    ]
    skipped = len(schedules) - len(pending_schedules)
    log.info("Skipping %d already-evaluated schedules", skipped)
    log.info(
        "Benchmarking %d schedules with worker_restart_interval=%d",
        len(pending_schedules),
        worker_restart_interval,
    )

    ok = skipped if not rerun_existing else 0
    fail = 0
    worker_context = mp.get_context("forkserver")

    try:
        for batch in _schedule_batches(pending_schedules, worker_restart_interval):
            result_queue = worker_context.Queue()
            process = worker_context.Process(
                target=_benchmark_schedule_batch_worker,
                args=(M, N, K, batch, runtime_config, result_queue),
            )
            process.start()
            log.info(
                "Started brute-force CUDA worker pid=%s for %d schedules",
                process.pid,
                len(batch),
            )

            for result in _iter_worker_results(process, result_queue):
                schedule = result["schedule"]
                tag = (
                    f"cta_m={schedule.cta_m} cta_n={schedule.cta_n} "
                    f"cta_k={schedule.cta_k} warps_m={schedule.warps_m} "
                    f"warps_n={schedule.warps_n} sm={schedule.use_shared_memory}"
                )
                log.info("[%d/%d] %s", result["index"] + 1, len(schedules), tag)
                if result["runtime_ms"] is None:
                    log.error("  -> failed: %s", result["error_msg"])
                    fail += 1
                else:
                    log.info(
                        "  -> %.3f ms | %.2f TFLOPS | %s",
                        result["runtime_ms"],
                        result["tflops"],
                        "PASS" if result["validation_passed"] else "MISMATCH",
                    )
                    ok += 1

                _insert(
                    conn,
                    schedule,
                    result["hash"],
                    result["compile_success"],
                    result["compile_time_ms"],
                    result["runtime_ms"],
                    result["tflops"],
                    result["validation_passed"],
                    result["error_msg"],
                    result["metadata"],
                    result["sm_count"],
                    replace_existing=rerun_existing,
                )
    finally:
        conn.close()

    print(f"\nM={M} N={N} K={K}: {ok} evaluated, {fail} failed - results in {db_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exhaustive GEMM schedule sweep")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dims",
        dest="dimensions",
        nargs=3,
        metavar=("M", "N", "K"),
        help="Single problem size to sweep (three integers)",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run every problem size found in the data file",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"JSON data file used with --all (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--worker-restart-interval",
        type=int,
        default=DEFAULT_WORKER_RESTART_INTERVAL,
        help=(
            "Number of schedules to benchmark per CUDA worker process; "
            "use 1 for maximum isolation or 0 to use one worker per problem"
        ),
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Recompute schedules already present in the sweep DB and replace their rows",
    )
    args = parser.parse_args()

    if args.all:
        problem_sizes = _load_problem_sizes(args.data)
        log.info("Loaded %d problem sizes from %s", len(problem_sizes), args.data)
    else:
        if len(args.dimensions) != 3:
            parser.error("Provide exactly three integers: M N K")
        problem_sizes = [
            (int(args.dimensions[0]), int(args.dimensions[1]), int(args.dimensions[2]))
        ]

    for M, N, K in problem_sizes:
        log.info("=== Sweeping M=%d N=%d K=%d ===", M, N, K)
        run_sweep(
            M,
            N,
            K,
            worker_restart_interval=args.worker_restart_interval,
            rerun_existing=args.rerun_existing,
        )


if __name__ == "__main__":
    starting_time = time.perf_counter()
    main()
    total_time = time.perf_counter() - starting_time
    print(f"Total execution time: {total_time:.2f} seconds")
