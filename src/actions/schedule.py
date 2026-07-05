from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Schedule:
    problem_m_size: int = None
    problem_n_size: int = None
    problem_k_size: int = None
    cta_m: Optional[int] = None
    cta_n: Optional[int] = None
    cta_k: Optional[int] = None
    warps_m: Optional[int] = None
    warps_n: Optional[int] = None
    use_shared_memory: Optional[int] = None

    _decision_order: list[str] = field(
        default_factory=lambda: [
            "cta_m",
            "cta_n",
            "cta_k",
            "warps_m",
            "warps_n",
            "use_shared_memory",
        ],
        repr=False,
    )
    _current_step: int = field(default=0, repr=False)

    @property
    def is_complete(self) -> bool:
        return self._current_step >= len(self._decision_order)

    @property
    def current_step(self) -> int:
        return self._current_step

    @property
    def decision_order(self) -> tuple[str, ...]:
        return tuple(self._decision_order)

    @property
    def n_decisions(self) -> int:
        return len(self._decision_order)

    @property
    def next_decision(self) -> str:
        if self.is_complete:
            raise IndexError("Schedule is complete and has no next decision")
        return self._decision_order[self._current_step]

    def add_decision(self, value: Any):
        param_name = self.next_decision
        setattr(self, param_name, value)
        self._current_step += 1

    def add_problem_size(self, m: int, n: int, k: int):
        self.problem_m_size = m
        self.problem_n_size = n
        self.problem_k_size = k
