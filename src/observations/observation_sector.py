from abc import ABC, abstractmethod

import numpy as np

from actions.schedule import Schedule
from actions.search_space import SearchSpace
from utilities.config import Config


def _log_normalize_ratio(a: float, b: float, max_log: float) -> float:
    if b == 0:
        return 0.5
    log_ratio = np.log2(np.maximum(a / b, 1e-10))
    return float(np.clip((log_ratio + max_log) / (2.0 * max_log), 0.0, 1.0))


def _log_normalize_positive(value: float, max_value: float) -> float:
    if value <= 0.0 or max_value <= 0.0:
        return 0.0
    normalized = np.log2(value + 1.0) / np.log2(max_value + 1.0)
    return float(np.clip(normalized, 0.0, 1.0))


def _shared_memory_bytes(state: Schedule, buffer_count: int) -> float:
    if state.cta_m is None or state.cta_n is None or state.cta_k is None:
        return 0.0
    return float((state.cta_m + state.cta_n) * state.cta_k * 2 * buffer_count)


class ObservationSector(ABC):
    @abstractmethod
    def observe(self, state: Schedule) -> np.ndarray:
        pass

    @property
    def size(self) -> int:
        return self._size


class TargetBoundsObservationSector(ObservationSector):
    def __init__(self):
        self._size = 5

    def observe(self, state: Schedule) -> np.ndarray:
        max_dimension = float(Config.current().observation.max_dimension)
        max_log = np.log2(max_dimension)

        effective_m_size = state.problem_m_size
        effective_n_size = state.problem_n_size
        effective_k_size = state.problem_k_size

        if state.cta_m is not None:
            effective_m_size = state.problem_m_size // state.cta_m

            if state.warps_m is not None:
                effective_k_size = effective_k_size // state.warps_m

        if state.cta_n is not None:
            effective_n_size = state.problem_n_size // state.cta_n

            if state.warps_n is not None:
                effective_k_size = effective_k_size // state.warps_n

        if state.cta_k is not None:
            effective_k_size = state.problem_k_size // state.cta_k

        bounds = np.array(
            [
                effective_m_size,
                effective_n_size,
                effective_k_size,
            ],
            dtype=np.float32,
        )
        normalized = np.clip(bounds / max_dimension, 0.0, 1.0)
        m_k_ratio = _log_normalize_ratio(effective_m_size, effective_k_size, max_log)
        k_n_ratio = _log_normalize_ratio(effective_k_size, effective_n_size, max_log)
        return np.concatenate([normalized, [m_k_ratio, k_n_ratio]]).astype(np.float32)


class ScheduleObservationSector(ObservationSector):
    def __init__(self, search_space: SearchSpace | None = None):
        self._decision_names = search_space.decision_order
        self._max_values = np.array(
            [max(search_space.options[name]) for name in self._decision_names],
            dtype=np.float32,
        )
        self._size = len(self._decision_names)

    def observe(self, state: Schedule) -> np.ndarray:
        selected_values = np.array(
            [
                getattr(state, decision_name) or 0
                for decision_name in self._decision_names
            ],
            dtype=np.float32,
        )
        return selected_values / self._max_values


class ProblemSizeObservationSector(ObservationSector):
    def __init__(self):
        self._size = 5

    def observe(self, state: Schedule) -> np.ndarray:
        max_dimension = float(Config.current().observation.max_dimension)
        max_log = np.log2(max_dimension)

        m = float(state.problem_m_size)
        n = float(state.problem_n_size)
        k = float(state.problem_k_size)

        sizes = np.clip(np.array([m, n, k], dtype=np.float32) / max_dimension, 0.0, 1.0)

        m_k_ratio = _log_normalize_ratio(m, k, max_log)
        k_n_ratio = _log_normalize_ratio(k, n, max_log)
        return np.concatenate([sizes, [m_k_ratio, k_n_ratio]]).astype(np.float32)


class ArithmeticIntensityObservationSector(ObservationSector):
    def __init__(self):
        self._size = 1

    def observe(self, state: Schedule) -> np.ndarray:
        m = float(state.problem_m_size)
        n = float(state.problem_n_size)
        k = float(state.problem_k_size)
        flop = 2.0 * m * n * k
        bytes_moved = 2.0 * m * k + 2.0 * k * n + 8.0 * m * n
        arithmetic_intensity = flop / bytes_moved if bytes_moved > 0.0 else 0.0
        normalized = _log_normalize_positive(
            arithmetic_intensity, Config.current().observation.max_arithmetic_intensity
        )
        return np.array([normalized], dtype=np.float32)


class SharedMemoryAvailabilityObservationSector(ObservationSector):
    def __init__(self):
        self._size = 2

    def observe(self, state: Schedule) -> np.ndarray:
        max_shared_memory = float(Config.current().gpu.max_shared_memory_per_block)
        if max_shared_memory <= 0.0:
            return np.zeros(self._size, dtype=np.float32)

        normal_shared_memory = _shared_memory_bytes(state, buffer_count=1)
        double_buffer_shared_memory = _shared_memory_bytes(state, buffer_count=2)
        available_memory = np.array(
            [
                max_shared_memory - normal_shared_memory,
                max_shared_memory - double_buffer_shared_memory,
            ],
            dtype=np.float32,
        )
        return np.clip(available_memory / max_shared_memory, 0.0, 1.0).astype(
            np.float32
        )


class ProgressObservationSector(ObservationSector):
    def __init__(self):
        self._size = 1

    def observe(self, state: Schedule) -> np.ndarray:
        progress = state.current_step / state.n_decisions
        return np.array([progress], dtype=np.float32)
