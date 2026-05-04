"""Plain data structures shared across gpu-gate.

These types carry no behaviour and no NVML dependency, which keeps the
selection logic in :mod:`gpu_gate.selector` pure and trivially testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class GpuStatus:
    """A point-in-time snapshot of a single GPU."""

    index: int
    name: str
    uuid: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_pct: int

    @property
    def memory_free_mb(self) -> int:
        return max(0, self.memory_total_mb - self.memory_used_mb)

    @property
    def memory_used_pct(self) -> float:
        if self.memory_total_mb <= 0:
            return 0.0
        return 100.0 * self.memory_used_mb / self.memory_total_mb


@dataclass(frozen=True, slots=True)
class Requirements:
    """What a caller needs before a GPU is considered usable."""

    count: int = 1
    min_free_mb: int = 0
    max_utilization_pct: int = 100
    exclude: frozenset[int] = field(default_factory=frozenset)
    include: frozenset[int] | None = None

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("count must be >= 1")
        if self.min_free_mb < 0:
            raise ValueError("min_free_mb must be >= 0")
        if not 0 <= self.max_utilization_pct <= 100:
            raise ValueError("max_utilization_pct must be between 0 and 100")


@dataclass(frozen=True, slots=True)
class Selection:
    """The result of a successful selection."""

    indices: tuple[int, ...]

    @property
    def cuda_visible_devices(self) -> str:
        return ",".join(str(i) for i in self.indices)
