import numpy as np

from actions.schedule import Schedule
from actions.search_space import SearchSpace
from observations.observation_sector import (
    ArithmeticIntensityObservationSector,
    ProblemSizeObservationSector,
    ProgressObservationSector,
    ScheduleObservationSector,
    SharedMemoryAvailabilityObservationSector,
    TargetBoundsObservationSector,
)
from utilities.config import Config


class ObservationEncoder:
    def __init__(self, search_space: SearchSpace | None = None):
        active_search_space = search_space or SearchSpace()
        self.sectors = [
            ProblemSizeObservationSector(),
            TargetBoundsObservationSector(),
        ]
        observation_config = Config.current().observation
        if observation_config.include_arithmetic_intensity:
            self.sectors.append(ArithmeticIntensityObservationSector())
        if observation_config.include_shared_memory_availability:
            self.sectors.append(SharedMemoryAvailabilityObservationSector())
        self.sectors.extend(
            [
                ScheduleObservationSector(active_search_space),
                ProgressObservationSector(),
            ]
        )

    def encode(self, schedule: Schedule) -> np.ndarray:
        return np.concatenate([sector.observe(schedule) for sector in self.sectors])

    @property
    def size(self) -> int:
        return sum(sector.size for sector in self.sectors)
