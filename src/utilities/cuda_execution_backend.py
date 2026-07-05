import logging
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from cuda.bindings import driver
from mlir.ir import Context, Module

log = logging.getLogger(__name__)


class BenchmarkTimeoutError(RuntimeError):
    def __init__(self, elapsed_ms: float, timeout_ms: float):
        self.elapsed_ms = elapsed_ms
        self.timeout_ms = timeout_ms
        super().__init__(
            f"Kernel exceeded timeout: {elapsed_ms:.2f} ms > {timeout_ms:.2f} ms"
        )


@dataclass(frozen=True)
class RunParameters:
    """Immutable configuration for a single GPU kernel launch."""

    ptx_code: str
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    kernel_args: tuple
    kernel_name: str
    warmup_runs: int = 3
    benchmark_runs: int = 5
    timeout_ms: float = 0.0


@dataclass(frozen=True)
class KernelMetadata:
    registers_per_thread: int
    static_shared_memory_bytes: int
    local_memory_bytes: int
    max_threads_per_block: int
    block_threads: int
    block_warps: int
    resident_ctas_per_sm: int
    theoretical_occupancy: float


@dataclass(frozen=True)
class RunResult:
    runtime_ms: float
    tflops: float
    metadata: KernelMetadata


def extract_ptx(mlir_str: str) -> str:
    """Parses a compiled MLIR module and extracts the embedded PTX assembly."""
    with Context():
        module = Module.parse(mlir_str)
        for op in module.body.operations:
            if op.name == "gpu.binary":
                obj = str(op.attributes["objects"])
                start = obj.find('assembly = "') + len('assembly = "')
                end = obj.rfind('"')
                ptx = obj[start:end]
                return (
                    ptx.replace("\\0A", "\n").replace("\\09", "\t").replace("\\22", '"')
                )
    return ""


def compute_gemm_tflops(m: int, n: int, k: int, time_ms: float) -> float:
    if time_ms <= 0:
        return 0.0
    return (2.0 * m * n * k) / (time_ms * 1e-3) / 1e12


def _check(err: driver.CUresult) -> None:
    if err.value != 0:
        _, err_bytes = driver.cuGetErrorName(err)
        err_str = err_bytes.decode("utf-8")
        log.error("CUDA error: %s (code %d)", err_str, err.value)
        raise RuntimeError(f"CUDA Error: {err_str} (Code: {err.value})")


class CudaExecutionBackend:
    def __init__(self, device_id: int = 0):
        (err,) = driver.cuInit(0)
        _check(err)

        err, self.device = driver.cuDeviceGet(device_id)
        _check(err)

        err, self.context = driver.cuDevicePrimaryCtxRetain(self.device)
        _check(err)
        (err,) = driver.cuCtxSetCurrent(self.context)
        _check(err)

        err, self.start_event = driver.cuEventCreate(0)
        _check(err)
        err, self.end_event = driver.cuEventCreate(0)
        _check(err)

        self.sm_count = self._device_attribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        )
        self.warp_size = self._device_attribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_WARP_SIZE
        )
        self.max_threads_per_sm = self._device_attribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.context:
            (err,) = driver.cuDevicePrimaryCtxRelease(self.device)
            _check(err)

    def run(
        self,
        params: RunParameters,
        reset_fn: Optional[Callable[[], None]] = None,
    ) -> float:
        kernel, module = self._load_kernel(params)
        try:
            self._warmup(kernel, params, reset_fn)
            return self._benchmark(kernel, params, reset_fn)
        finally:
            self._unload_module(module)

    def run_with_metrics(
        self,
        params: RunParameters,
        m: int,
        n: int,
        k: int,
        reset_fn: Optional[Callable[[], None]] = None,
    ) -> RunResult:
        kernel, module = self._load_kernel(params)
        try:
            metadata = self.kernel_metadata(kernel, params)
            self._warmup(kernel, params, reset_fn)
            min_time = self._benchmark(kernel, params, reset_fn)
            tflops = compute_gemm_tflops(m, n, k, min_time)
            return RunResult(runtime_ms=min_time, tflops=tflops, metadata=metadata)
        finally:
            self._unload_module(module)

    def kernel_metadata(self, kernel, params: RunParameters) -> KernelMetadata:
        block_threads = params.block[0] * params.block[1] * params.block[2]
        launch_shared_memory_bytes = 0
        resident_ctas_per_sm = self._active_blocks_per_sm(
            kernel, block_threads, launch_shared_memory_bytes
        )

        return KernelMetadata(
            registers_per_thread=self._function_attribute(
                kernel, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS
            ),
            static_shared_memory_bytes=self._function_attribute(
                kernel, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
            ),
            local_memory_bytes=self._function_attribute(
                kernel, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            ),
            max_threads_per_block=self._function_attribute(
                kernel,
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            ),
            block_threads=block_threads,
            block_warps=(block_threads + self.warp_size - 1) // self.warp_size,
            resident_ctas_per_sm=resident_ctas_per_sm,
            theoretical_occupancy=(
                resident_ctas_per_sm * block_threads / self.max_threads_per_sm
                if self.max_threads_per_sm > 0
                else 0.0
            ),
        )

    def _function_attribute(self, kernel, attribute) -> int:
        err, value = driver.cuFuncGetAttribute(attribute, kernel)
        _check(err)
        return int(value)

    def _device_attribute(self, attribute) -> int:
        err, value = driver.cuDeviceGetAttribute(attribute, self.device)
        _check(err)
        return int(value)

    def _active_blocks_per_sm(
        self, kernel, block_threads: int, launch_shared_memory_bytes: int
    ) -> int:
        err, value = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            kernel, block_threads, launch_shared_memory_bytes
        )
        _check(err)
        return int(value)

    def _load_kernel(self, params: RunParameters):
        err, module = driver.cuModuleLoadData(params.ptx_code.encode("utf-8"))
        _check(err)
        err, kernel = driver.cuModuleGetFunction(
            module, params.kernel_name.encode("utf-8")
        )
        _check(err)
        log.debug(
            "Loaded kernel '%s'  grid=%s  block=%s",
            params.kernel_name,
            params.grid,
            params.block,
        )
        return kernel, module

    def _unload_module(self, module) -> None:
        (err,) = driver.cuModuleUnload(module)
        _check(err)

    def _tic(self) -> None:
        (err,) = driver.cuEventRecord(self.start_event, 0)
        _check(err)

    def _toc(self) -> float:
        (err,) = driver.cuEventRecord(self.end_event, 0)
        _check(err)
        (err,) = driver.cuEventSynchronize(self.end_event)
        _check(err)
        err, elapsed_time = driver.cuEventElapsedTime(self.start_event, self.end_event)
        _check(err)
        return elapsed_time

    def _warmup(
        self,
        kernel,
        params: RunParameters,
        reset_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        for _ in range(params.warmup_runs):
            if reset_fn is not None:
                reset_fn()
            self._tic()
            self._launch_kernel(kernel, params)
            elapsed_ms = self._toc()
            if params.timeout_ms > 0 and elapsed_ms > params.timeout_ms:
                raise BenchmarkTimeoutError(elapsed_ms, params.timeout_ms)

    def _benchmark(
        self,
        kernel,
        params: RunParameters,
        reset_fn: Optional[Callable[[], None]] = None,
    ) -> float:
        times: List[float] = []
        for i in range(params.benchmark_runs):
            if reset_fn is not None:
                reset_fn()
            self._tic()
            self._launch_kernel(kernel, params)
            elapsed_ms = self._toc()
            if params.timeout_ms > 0 and elapsed_ms > params.timeout_ms:
                raise BenchmarkTimeoutError(elapsed_ms, params.timeout_ms)
            times.append(elapsed_ms)
        return float(np.min(times))

    def _launch_kernel(self, kernel, params: RunParameters) -> None:
        (err,) = driver.cuLaunchKernel(
            kernel,
            params.grid[0],
            params.grid[1],
            params.grid[2],
            params.block[0],
            params.block[1],
            params.block[2],
            0,
            0,
            params.kernel_args,
            0,
        )
        _check(err)
