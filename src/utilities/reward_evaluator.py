from __future__ import annotations

import logging
import math
import multiprocessing as mp
import sys
import time
import traceback
from queue import Empty
from typing import TYPE_CHECKING, Mapping, Optional

import numpy as np
import torch

from actions.masking import build_schedule_from_masked_decisions
from actions.schedule import Schedule
from transformations.planner import Planner
from utilities.config import Config, RuntimeConfig, SchedulerConfig
from utilities.cuda_execution_backend import (
    BenchmarkTimeoutError,
    KernelMetadata,
    RunParameters,
    RunResult,
    extract_ptx,
)
from utilities.evaluation_db import EvaluationDB, EvaluationResult
from utilities.gpu_devices import GPUResultValidator, TorchDeviceBuffer

if TYPE_CHECKING:
    from utilities.cuda_execution_backend import CudaExecutionBackend

log = logging.getLogger(__name__)

_WORKER_STOP = "stop"
_CV2_PACKAGE_PATH_SUFFIXES = ("/site-packages/cv2", "/dist-packages/cv2")
BASELINE_SOURCE_CONFIGURED_SCHEDULES = "configured_schedules"
BASELINE_SOURCE_CUBLAS = "cublas"


def _without_direct_cv2_package_path(paths: list[str]) -> list[str]:
    return [
        path
        for path in paths
        if not path.replace("\\", "/").endswith(_CV2_PACKAGE_PATH_SUFFIXES)
    ]


def _planner_subprocess(schedule: Schedule, result_queue: mp.Queue) -> None:
    try:
        mlir_str = Planner().plan(schedule)
        result_queue.put(("ok", mlir_str))
    except Exception as exc:
        result_queue.put(("error", repr(exc)))


def _cuda_reward_worker(
    request_queue: mp.Queue,
    response_queue: mp.Queue,
    runtime_config: RuntimeConfig,
    failure_penalty: float,
    baseline_tflops_by_problem: dict[tuple[int, int, int], float],
    config: SchedulerConfig,
) -> None:
    from utilities.cuda_execution_backend import CudaExecutionBackend

    try:
        with CudaExecutionBackend() as backend:
            evaluator = CudaRewardEvaluator(
                backend,
                failure_penalty=failure_penalty,
                runtime_config=runtime_config,
                baseline_tflops_by_problem=baseline_tflops_by_problem,
                config=config,
            )
            while True:
                message = request_queue.get()
                if message == _WORKER_STOP:
                    return

                request_id, schedule = message
                try:
                    result = evaluator._evaluate(schedule)
                    response_queue.put((request_id, "ok", result))
                    if evaluator._consume_worker_reset_request():
                        log.info("Restarting CUDA reward worker after CUDA failure")
                        return
                except Exception:
                    response_queue.put((request_id, "error", traceback.format_exc()))
    except Exception:
        response_queue.put((None, "error", traceback.format_exc()))


class CudaRewardEvaluator:
    def __init__(
        self,
        backend: CudaExecutionBackend | None,
        failure_penalty: float | None = None,
        runtime_config: RuntimeConfig | None = None,
        baseline_tflops_by_problem: Mapping[tuple[int, int, int], float] | None = None,
        db: Optional[EvaluationDB] = None,
        experiment_name: str = "experiment",
        config: SchedulerConfig | None = None,
    ) -> None:
        self.config = config or Config.current()
        self.backend = backend
        self.failure_penalty = (
            self.config.reward.failure_penalty
            if failure_penalty is None
            else failure_penalty
        )
        self.runtime_config = runtime_config or self.config.runtime.training
        self.baseline_tflops_by_problem = dict(baseline_tflops_by_problem or {})
        self.baseline_source = self.config.reward.baseline_source
        self._validate_reward_settings()
        self.planner_context = mp.get_context("fork")
        # CUDA driver/runtime state is not fork-safe when forking from the
        # trainer process. Forkserver gives reward workers a CUDA-clean parent.
        self.worker_context = mp.get_context("forkserver")
        self.db = db
        self.experiment_name = experiment_name
        self._step_count = 0
        self._baseline_cache: dict[tuple[int, int, int], float] = {}
        self._reset_worker_after_cuda_failure = False
        self._worker_process: mp.Process | None = None
        self._worker_request_queue: mp.Queue | None = None
        self._worker_response_queue: mp.Queue | None = None
        self._worker_request_id = 0
        self._worker_evaluation_count = 0
        self.last_result: Optional[EvaluationResult] = None

    def _validate_reward_settings(self) -> None:
        if self.baseline_source not in (
            BASELINE_SOURCE_CONFIGURED_SCHEDULES,
            BASELINE_SOURCE_CUBLAS,
        ):
            raise ValueError(
                "reward.baseline_source must be one of: "
                f"{BASELINE_SOURCE_CONFIGURED_SCHEDULES}, {BASELINE_SOURCE_CUBLAS}"
            )
        if not 0.0 <= self.config.reward.wave_quantization_bonus_threshold <= 1.0:
            raise ValueError(
                "reward.wave_quantization_bonus_threshold must be between 0 and 1"
            )
        if self.config.reward.wave_quantization_bonus < 0.0:
            raise ValueError("reward.wave_quantization_bonus must be non-negative")
        if self.config.reward.local_memory_penalty_per_kib < 0.0:
            raise ValueError(
                "reward.local_memory_penalty_per_kib must be non-negative"
            )

    def __call__(self, schedule: Schedule) -> float:
        self._step_count += 1

        if self.db is not None:
            cached = self.db.lookup(schedule)
            if cached is not None:
                log.info(
                    "Cache hit at step %d for schedule %s (reward=%.4f)",
                    self._step_count,
                    schedule,
                    cached.reward,
                )
                self.db.increment_hits(schedule)
                self.last_result = cached
                return cached.reward

        result = (
            self._evaluate_in_worker(schedule)
            if self.runtime_config.isolated_worker
            else self._evaluate(schedule)
        )
        self.last_result = result

        if self.db is not None:
            self.db.insert(self.experiment_name, self._step_count, schedule, result)

        return result.reward

    def close(self) -> None:
        self._stop_worker()

    def _consume_worker_reset_request(self) -> bool:
        should_reset = self._reset_worker_after_cuda_failure
        self._reset_worker_after_cuda_failure = False
        return should_reset

    def _evaluate_in_worker(self, schedule: Schedule) -> EvaluationResult:
        self._ensure_worker()
        assert self._worker_request_queue is not None
        assert self._worker_response_queue is not None

        self._worker_request_id += 1
        request_id = self._worker_request_id
        self._worker_request_queue.put((request_id, schedule))

        while True:
            worker_process = self._worker_process
            if worker_process is not None and not worker_process.is_alive():
                exitcode = worker_process.exitcode
                self._stop_worker()
                raise RuntimeError(
                    f"CUDA reward worker exited unexpectedly: {exitcode}"
                )

            try:
                response_id, status, payload = self._worker_response_queue.get(
                    timeout=1.0
                )
            except Empty:
                continue

            if response_id not in (request_id, None):
                raise RuntimeError(
                    f"Unexpected CUDA reward worker response id {response_id}; "
                    f"expected {request_id}"
                )
            if status == "error":
                self._stop_worker()
                raise RuntimeError(payload)

            self._worker_evaluation_count += 1
            self._restart_worker_if_needed()
            return payload

    def _ensure_worker(self) -> None:
        if self._worker_process is not None and self._worker_process.is_alive():
            return

        self._stop_worker()
        original_sys_path = sys.path.copy()
        sys.path[:] = _without_direct_cv2_package_path(sys.path)
        try:
            self._worker_request_queue = self.worker_context.Queue()
            self._worker_response_queue = self.worker_context.Queue()
            self._worker_process = self.worker_context.Process(
                target=_cuda_reward_worker,
                args=(
                    self._worker_request_queue,
                    self._worker_response_queue,
                    self.runtime_config,
                    self.failure_penalty,
                    self.baseline_tflops_by_problem,
                    self.config,
                ),
            )
            self._worker_process.start()
        finally:
            sys.path[:] = original_sys_path
        self._worker_evaluation_count = 0
        log.info("Started isolated CUDA reward worker pid=%s", self._worker_process.pid)

    def _restart_worker_if_needed(self) -> None:
        restart_interval = self.runtime_config.worker_restart_interval
        if restart_interval <= 0:
            return
        if self._worker_evaluation_count < restart_interval:
            return
        log.info(
            "Restarting CUDA reward worker after %d evaluations",
            self._worker_evaluation_count,
        )
        self._stop_worker()

    def _stop_worker(self) -> None:
        process = self._worker_process
        request_queue = self._worker_request_queue
        if process is not None and process.is_alive() and request_queue is not None:
            request_queue.put(_WORKER_STOP)
            process.join(timeout=10.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)

        self._worker_process = None
        self._worker_request_queue = None
        self._worker_response_queue = None
        self._worker_evaluation_count = 0

    def _get_baseline_tflops(self, M: int, N: int, K: int) -> float:
        key = (M, N, K)
        if key in self._baseline_cache:
            return self._baseline_cache[key]

        if self.baseline_source == BASELINE_SOURCE_CUBLAS:
            baseline_tflops = self._get_cublas_baseline_tflops(M, N, K)
        else:
            baseline_tflops = self._get_configured_schedule_baseline_tflops(M, N, K)

        self._baseline_cache[key] = baseline_tflops
        return baseline_tflops

    def _get_cublas_baseline_tflops(self, M: int, N: int, K: int) -> float:
        key = (M, N, K)
        if key not in self.baseline_tflops_by_problem:
            raise ValueError(f"Missing cuBLAS baseline TFLOPS for M={M} N={N} K={K}")

        baseline_tflops = float(self.baseline_tflops_by_problem[key])
        if baseline_tflops <= 0:
            raise ValueError(
                f"cuBLAS baseline TFLOPS must be positive for M={M} N={N} K={K}"
            )

        log.info(
            "cuBLAS baseline TFLOPS for M=%d N=%d K=%d: %.2f",
            M,
            N,
            K,
            baseline_tflops,
        )
        return baseline_tflops

    def _get_configured_schedule_baseline_tflops(self, M: int, N: int, K: int) -> float:
        candidate_tflops = []
        for baseline_params in self.runtime_config.baseline_schedules:
            candidate_tflops.append(
                self._run_baseline_schedule(M, N, K, baseline_params)
            )
            if self._reset_worker_after_cuda_failure:
                break

        best_tflops = max(candidate_tflops, default=0.0)

        log.info(
            "Best configured-schedule baseline TFLOPS for M=%d N=%d K=%d "
            "from %d schedules: %.2f",
            M,
            N,
            K,
            len(self.runtime_config.baseline_schedules),
            best_tflops,
        )
        return best_tflops

    def _run_baseline_schedule(
        self, M: int, N: int, K: int, baseline_params: tuple[int, ...]
    ) -> float:
        schedule = build_schedule_from_masked_decisions(M, N, K, baseline_params)
        if schedule is None:
            log.info(
                "Skipping baseline candidate %s for M=%d N=%d K=%d "
                "because the action mask rejects it",
                baseline_params,
                M,
                N,
                K,
            )
            return 0.0

        result_queue = self.planner_context.Queue()
        planner_process = self.planner_context.Process(
            target=_planner_subprocess, args=(schedule, result_queue), daemon=True
        )
        planner_process.start()
        planner_process.join(timeout=self.runtime_config.baseline_compile_timeout_s)

        if planner_process.is_alive():
            planner_process.terminate()
            planner_process.join()
            log.warning(
                "Baseline planner timed out after %.1fs for schedule %s",
                self.runtime_config.baseline_compile_timeout_s,
                schedule,
            )
            return 0.0

        if result_queue.empty():
            log.warning(
                "Baseline planner exited without a result for schedule %s", schedule
            )
            return 0.0

        status, payload = result_queue.get()
        if status == "error":
            log.warning(
                "Baseline planner failed for schedule %s: %s", schedule, payload
            )
            return 0.0

        ptx_code = extract_ptx(payload)
        if not ptx_code:
            log.warning("Baseline PTX extraction failed for schedule %s", schedule)
            return 0.0

        run = self._run_ptx(ptx_code, schedule, M, N, K)
        tflops = run.tflops if run is not None else 0.0
        log.info(
            "Baseline candidate %s for M=%d N=%d K=%d: %.2f TFLOPS",
            baseline_params,
            M,
            N,
            K,
            tflops,
        )
        return tflops

    def _run_ptx(
        self, ptx_code: str, schedule: Schedule, M: int, N: int, K: int
    ) -> Optional[RunResult]:
        if self.backend is None:
            raise RuntimeError("CUDA backend is required outside isolated worker mode")

        d_A: TorchDeviceBuffer | None = None
        d_B: TorchDeviceBuffer | None = None
        d_C: TorchDeviceBuffer | None = None
        reference: torch.Tensor | None = None
        try:
            d_A = TorchDeviceBuffer(
                torch.randn(M, K, dtype=torch.float16, device="cuda")
            )
            d_B = TorchDeviceBuffer(
                torch.randn(K, N, dtype=torch.float16, device="cuda")
            )
            d_C = TorchDeviceBuffer(
                torch.zeros(M, N, dtype=torch.float32, device="cuda")
            )

            with d_A as buf_a, d_B as buf_b, d_C as buf_c:

                def reset_output_buffer() -> None:
                    buf_c.zero()
                    torch.cuda.synchronize()

                grid = (M // schedule.cta_m, N // schedule.cta_n, 1)
                block = (schedule.warps_m * 32, schedule.warps_n, 1)
                params = RunParameters(
                    ptx_code=ptx_code,
                    grid=grid,
                    block=block,
                    kernel_args=(
                        (buf_a.device_ptr, buf_b.device_ptr, buf_c.device_ptr),
                        (None, None, None),
                    ),
                    warmup_runs=self.runtime_config.warmup_runs,
                    benchmark_runs=self.runtime_config.benchmark_runs,
                    timeout_ms=self.runtime_config.timeout_ms,
                    kernel_name=self.runtime_config.module_name,
                )
                run_result = self.backend.run_with_metrics(
                    params, M, N, K, reset_fn=reset_output_buffer
                )

                reference = torch.matmul(d_A.tensor.float(), d_B.tensor.float())
                validator = GPUResultValidator()
                passed = validator.validate(d_C.tensor, reference)

                if not passed:
                    log.warning(
                        "Result mismatch for schedule %s: computed vs reference differ",
                        schedule,
                    )
                    return None

                return run_result
        except BenchmarkTimeoutError as exc:
            log.warning("Kernel timeout (%.2f ms)", exc.elapsed_ms)
            return None
        except Exception:
            self._reset_worker_after_cuda_failure = True
            log.warning("Kernel execution failed", exc_info=True)
            return None
        finally:
            del reference, d_C, d_B, d_A
            self._release_cuda_memory()

    def _release_cuda_memory(self) -> None:
        try:
            torch.cuda.synchronize()
        except Exception:
            log.debug("CUDA synchronize during cleanup failed", exc_info=True)
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            log.debug("CUDA cache cleanup failed", exc_info=True)

    def _calculate_speedup(self, tflops: float, baseline_tflops: float) -> float:
        if baseline_tflops <= 0:
            return 0.0
        return float(tflops / baseline_tflops)

    def _calculate_reward(self, tflops: float, baseline_tflops: float) -> float:
        speedup = self._calculate_speedup(tflops, baseline_tflops)
        if speedup <= 0:
            return self.failure_penalty
        return float(np.tanh(np.log(speedup)))

    def _metadata_reward_adjustment(
        self, schedule: Schedule, metadata: KernelMetadata
    ) -> tuple[float, float | None, int | None]:
        if not self.config.reward.metadata_reward_enabled:
            return 0.0, None, None

        wave_quantization = self._calculate_wave_quantization(schedule, metadata)
        local_memory_bytes = metadata.local_memory_bytes
        adjustment = 0.0
        if (
            wave_quantization is not None
            and wave_quantization > self.config.reward.wave_quantization_bonus_threshold
        ):
            adjustment += self.config.reward.wave_quantization_bonus
        if local_memory_bytes > 0:
            adjustment -= (
                local_memory_bytes / 1024.0
            ) * self.config.reward.local_memory_penalty_per_kib
        return adjustment, wave_quantization, local_memory_bytes

    def _calculate_wave_quantization(
        self, schedule: Schedule, metadata: KernelMetadata
    ) -> float | None:
        if self.backend is None:
            return None
        sm_count = getattr(self.backend, "sm_count", None)
        if sm_count is None or sm_count <= 0 or metadata.resident_ctas_per_sm <= 0:
            return None
        if None in (
            schedule.problem_m_size,
            schedule.problem_n_size,
            schedule.cta_m,
            schedule.cta_n,
        ):
            return None

        total_ctas = math.ceil(schedule.problem_m_size / schedule.cta_m) * math.ceil(
            schedule.problem_n_size / schedule.cta_n
        )
        capacity_per_wave = sm_count * metadata.resident_ctas_per_sm
        waves = math.ceil(total_ctas / capacity_per_wave)
        return total_ctas / (waves * capacity_per_wave)

    def _evaluate(self, schedule: Schedule) -> EvaluationResult:
        M = schedule.problem_m_size
        N = schedule.problem_n_size
        K = schedule.problem_k_size

        baseline_tflops = self._get_baseline_tflops(M, N, K)

        compile_start = time.perf_counter()
        result_queue = self.planner_context.Queue()
        planner_process = self.planner_context.Process(
            target=_planner_subprocess,
            args=(schedule, result_queue),
            daemon=True,
        )
        planner_process.start()
        planner_process.join(timeout=self.runtime_config.compile_timeout_s)
        compile_time_ms = (time.perf_counter() - compile_start) * 1_000.0

        def _failure(compile_success: bool = False) -> EvaluationResult:
            return EvaluationResult(
                compile_success=compile_success,
                reward=self.failure_penalty,
                compile_time_ms=compile_time_ms,
                baseline_tflops=baseline_tflops,
            )

        if planner_process.is_alive():
            planner_process.terminate()
            planner_process.join()
            log.warning(
                "Planner killed after exceeding timeout of %.1fs for schedule %s",
                self.runtime_config.compile_timeout_s,
                schedule,
            )
            return _failure()

        if result_queue.empty():
            log.warning("Planner exited without a result for schedule %s", schedule)
            return _failure()

        status, payload = result_queue.get()
        if status == "error":
            log.warning("Planner failed for schedule %s: %s", schedule, payload)
            return _failure()

        ptx_code = extract_ptx(payload)
        if not ptx_code:
            log.warning("PTX extraction failed for schedule %s", schedule)
            return _failure()

        run = self._run_ptx(ptx_code, schedule, M, N, K)
        if run is None:
            return _failure(compile_success=True)

        runtime_ms = run.runtime_ms
        tflops = run.tflops

        speedup = self._calculate_speedup(tflops, baseline_tflops)
        base_reward = self._calculate_reward(tflops, baseline_tflops)
        metadata_adjustment, wave_quantization, local_memory_bytes = (
            self._metadata_reward_adjustment(schedule, run.metadata)
        )
        reward = max(self.failure_penalty, base_reward + metadata_adjustment)

        log.info(
            "Kernel: %.3f ms | %.2f TFLOPS | baseline %.2f TFLOPS | "
            "speedup %.4fx | reward %.4f | metadata_adjustment %.4f | "
            "wq %s | local_memory %s B",
            runtime_ms,
            tflops,
            baseline_tflops,
            speedup,
            reward,
            metadata_adjustment,
            f"{wave_quantization:.3f}" if wave_quantization is not None else "n/a",
            local_memory_bytes if local_memory_bytes is not None else "n/a",
        )
        return EvaluationResult(
            compile_success=True,
            reward=reward,
            runtime_ms=runtime_ms,
            tflops=tflops,
            compile_time_ms=compile_time_ms,
            baseline_tflops=baseline_tflops,
        )
