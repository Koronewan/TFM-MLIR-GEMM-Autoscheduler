from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import gymnasium
import numpy as np
from gymnasium import spaces

from actions.masking import Masking
from actions.schedule import Schedule
from actions.search_space import SearchSpace
from observations.observation_encoder import ObservationEncoder
from utilities.reward_evaluator import CudaRewardEvaluator

if TYPE_CHECKING:
    from utilities.cuda_execution_backend import CudaExecutionBackend

log = logging.getLogger(__name__)

ProblemSize = tuple[int, int, int]


class TrainingEnvironment(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        backend: CudaExecutionBackend,
        problem_sizes: list[ProblemSize],
        search_space: SearchSpace,
        reward_evaluator: CudaRewardEvaluator,
    ):
        super().__init__()

        self.backend = backend
        self.search_space = search_space or SearchSpace()
        self.masking = Masking(self.search_space)
        self.observation_encoder = ObservationEncoder(self.search_space)
        self.problem_sizes = problem_sizes
        self.reward_evaluator = reward_evaluator
        self.schedule: Schedule | None = None
        self.current_problem_index: int | None = None

        self.action_space = spaces.Discrete(self.search_space.action_size)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.observation_encoder.size,),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        problem_index, problem_size = self._select_problem(options or {})
        self.schedule = Schedule()
        self.schedule.add_problem_size(*problem_size)
        self.current_problem_index = problem_index

        log.debug(
            "Starting schedule problem_index=%s M=%d N=%d K=%d",
            problem_index,
            problem_size[0],
            problem_size[1],
            problem_size[2],
        )
        return self._observation(), self._info(reward=0.0)

    def step(
        self, action: np.ndarray | int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.schedule is None:
            raise RuntimeError("Environment must be reset before step()")

        flat_action_index = int(np.asarray(action).item())

        decision_name = self.schedule.next_decision
        decision_value = self.search_space.decode_flat_action(
            decision_name, flat_action_index
        )
        self.schedule.add_decision(decision_value)

        log.debug(
            "Selected %s=%s for problem_index=%s",
            decision_name,
            decision_value,
            self.current_problem_index,
        )

        terminated = self.schedule.is_complete
        reward = self._reward() if terminated else 0.0
        info = self._info(reward=reward)

        if terminated:
            self._log_completion(reward)

        return self._observation(), reward, terminated, False, info

    def get_action_masks(self) -> np.ndarray:
        if self.schedule is None:
            return np.ones(self.search_space.action_size, dtype=bool)
        return self.masking.get_mask(self.schedule)

    def _select_problem(
        self, options: dict[str, Any]
    ) -> tuple[int | None, ProblemSize]:
        if "problem_size" in options:
            return None, _coerce_problem_size(options["problem_size"])
        if "problem_index" in options:
            problem_index = int(options["problem_index"])
            return problem_index, self.problem_sizes[problem_index]

        problem_index = int(self.np_random.integers(len(self.problem_sizes)))
        return problem_index, self.problem_sizes[problem_index]

    def _reward(self) -> float:
        assert self.schedule is not None
        return float(self.reward_evaluator(self.schedule))

    def _observation(self) -> np.ndarray:
        assert self.schedule is not None
        return self.observation_encoder.encode(self.schedule).astype(np.float32)

    def _info(self, reward: float) -> dict[str, Any]:
        assert self.schedule is not None
        return {
            "problem_index": self.current_problem_index,
            "problem_size": (
                self.schedule.problem_m_size,
                self.schedule.problem_n_size,
                self.schedule.problem_k_size,
            ),
            "schedule_complete": self.schedule.is_complete,
            "reward": reward,
            "schedule": self._schedule_snapshot(),
        }

    def _schedule_snapshot(self) -> dict[str, Any]:
        assert self.schedule is not None
        return {
            decision_name: getattr(self.schedule, decision_name)
            for decision_name in self.schedule.decision_order
        }

    def _log_completion(self, reward: float) -> None:
        assert self.schedule is not None
        log.info(
            "Completed schedule problem_index=%s M=%d N=%d K=%d reward=%.4f schedule=%s",
            self.current_problem_index,
            self.schedule.problem_m_size,
            self.schedule.problem_n_size,
            self.schedule.problem_k_size,
            reward,
            self._schedule_snapshot(),
        )


def _coerce_problem_size(problem_size: Any) -> ProblemSize:
    if isinstance(problem_size, dict):
        return (
            int(problem_size.get("M", problem_size.get("m"))),
            int(problem_size.get("N", problem_size.get("n"))),
            int(problem_size.get("K", problem_size.get("k"))),
        )
    m_size, n_size, k_size = problem_size
    return int(m_size), int(n_size), int(k_size)
