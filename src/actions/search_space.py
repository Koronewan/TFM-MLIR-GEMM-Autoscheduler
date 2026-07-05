from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SearchSpace:
    options: dict[str, tuple[Any, ...]] = field(
        default_factory=lambda: {
            "cta_m": (16, 32, 64, 128, 256),
            "cta_n": (16, 32, 64, 128, 256),
            "cta_k": (16, 32, 64, 128),
            "warps_m": (1, 2, 4, 8),
            "warps_n": (1, 2, 4, 8),
            # 0 = no shared memory, 1 = shared memory, 2 = double buffering
            "use_shared_memory": (0, 1, 2),
        }
    )

    def build_action_space(self) -> np.ndarray[int]:
        return np.array([len(choices) for choices in self.options.values()], dtype=int)

    @property
    def decision_order(self) -> tuple[str, ...]:
        return tuple(self.options.keys())

    @property
    def action_size(self) -> int:
        return sum(len(choices) for choices in self.options.values())

    def action_slice(self, param_name: str) -> slice:
        start_index = 0
        for decision_name, choices in self.options.items():
            end_index = start_index + len(choices)
            if decision_name == param_name:
                return slice(start_index, end_index)
            start_index = end_index
        raise KeyError(f"Unknown schedule decision {param_name!r}")

    def decode_flat_action(self, param_name: str, action_index: int) -> Any:
        decision_slice = self.action_slice(param_name)
        local_action_index = action_index - decision_slice.start
        return self.decode_action(param_name, local_action_index)

    def decode_action(self, param_name: str, action_index: int) -> Any:
        choices = self.options[param_name]

        if not (0 <= action_index < len(choices)):
            raise ValueError(
                f"Action index {action_index} is out of bounds for {param_name} (max {len(choices) - 1})"
            )

        return choices[action_index]
