from typing import Any

import numpy as np

from actions.schedule import Schedule
from actions.search_space import SearchSpace
from utilities.config import Config


def build_schedule_from_masked_decisions(
    m_size: int,
    n_size: int,
    k_size: int,
    decision_values: tuple[Any, ...] | list[Any],
    search_space: SearchSpace | None = None,
) -> Schedule | None:
    active_search_space = search_space or SearchSpace()
    masking = Masking(active_search_space)
    schedule = Schedule()
    schedule.add_problem_size(m_size, n_size, k_size)

    for decision_value in decision_values:
        if schedule.is_complete:
            return None
        if not masking.is_valid_decision(schedule, decision_value):
            return None
        schedule.add_decision(decision_value)

    return schedule if schedule.is_complete else None


def _mask_cta_m(schedule: Schedule, search_space: SearchSpace) -> np.ndarray[bool]:
    mask = np.array([False] * len(search_space.options["cta_m"]), dtype=bool)

    for index, m_options in enumerate(search_space.options["cta_m"]):
        if (
            m_options <= schedule.problem_m_size
            and schedule.problem_m_size % m_options == 0
        ):
            mask[index] = True

    return mask


def _mask_cta_n(schedule: Schedule, search_space: SearchSpace) -> np.ndarray[bool]:
    mask = np.array([False] * len(search_space.options["cta_n"]), dtype=bool)

    for index, n_options in enumerate(search_space.options["cta_n"]):
        if (
            n_options <= schedule.problem_n_size
            and schedule.problem_n_size % n_options == 0
        ):
            mask[index] = True

    return mask


def _mask_cta_k(schedule: Schedule, search_space: SearchSpace) -> np.ndarray[bool]:
    mask = np.array([False] * len(search_space.options["cta_k"]), dtype=bool)

    for index, k_options in enumerate(search_space.options["cta_k"]):
        if (
            k_options <= schedule.problem_k_size
            and schedule.problem_k_size % k_options == 0
        ):
            mask[index] = True

    return mask


def _mask_warp_m(schedule: Schedule, search_space: SearchSpace) -> np.ndarray[bool]:
    mask = np.array([False] * len(search_space.options["warps_m"]), dtype=bool)

    threads_per_warp = 32
    max_threads_per_cta = 1024

    for index, warp_m_option in enumerate(search_space.options["warps_m"]):
        if (
            warp_m_option * threads_per_warp <= max_threads_per_cta
            and schedule.cta_m // warp_m_option >= 16
        ):
            mask[index] = True

    return mask


def _mask_warp_n(schedule: Schedule, search_space: SearchSpace) -> np.ndarray[bool]:
    mask = np.array([False] * len(search_space.options["warps_n"]), dtype=bool)

    threads_per_warp = 32
    max_threads_per_cta = 1024

    for index, warp_n_option in enumerate(search_space.options["warps_n"]):
        if (
            schedule.warps_m * warp_n_option * threads_per_warp <= max_threads_per_cta
            and schedule.cta_n // warp_n_option >= 16
        ):
            mask[index] = True

    return mask


def _mask_shared_memory(
    schedule: Schedule, search_space: SearchSpace
) -> np.ndarray[bool]:
    mask = np.array(
        [False] * len(search_space.options["use_shared_memory"]), dtype=bool
    )

    if (
        schedule.cta_m * schedule.cta_k * 2 + schedule.cta_n * schedule.cta_k * 2
        <= Config.current().gpu.max_shared_memory_per_block
    ):
        mask[1] = True  # Enable shared memory option

    if (
        schedule.cta_m * schedule.cta_k * 4 + schedule.cta_n * schedule.cta_k * 4
        <= Config.current().gpu.max_shared_memory_per_block
    ):
        mask[2] = True  # Enable double buffering option

    # No shared memory option is always valid, so enable it
    mask[0] = True
    return mask


class Masking:
    _masking_functions = {
        "cta_m": _mask_cta_m,
        "cta_n": _mask_cta_n,
        "cta_k": _mask_cta_k,
        "warps_m": _mask_warp_m,
        "warps_n": _mask_warp_n,
        "use_shared_memory": _mask_shared_memory,
    }

    def __init__(self, search_space: SearchSpace | None = None):
        self.search_space = search_space or SearchSpace()

    def is_valid_decision(self, schedule: Schedule, decision_value: Any) -> bool:
        if schedule.is_complete:
            return False

        decision_name = schedule.next_decision
        choices = self.search_space.options[decision_name]
        try:
            decision_index = choices.index(decision_value)
        except ValueError:
            return False

        try:
            mask = self.get_mask(schedule)
        except ValueError:
            return False

        decision_slice = self.search_space.action_slice(decision_name)
        return bool(mask[decision_slice][decision_index])

    def get_mask(self, schedule: Schedule) -> np.ndarray[bool]:
        mask = np.zeros(self.search_space.action_size, dtype=bool)
        if schedule.is_complete:
            return mask

        decision_name = schedule.next_decision
        decision_slice = self.search_space.action_slice(decision_name)
        mask[decision_slice] = self._masking_functions[decision_name](
            schedule, self.search_space
        )

        # If no valid options, error out
        if not mask[decision_slice].any():
            raise ValueError(
                f"No valid options for {decision_name} with current schedule state"
            )

        return mask
