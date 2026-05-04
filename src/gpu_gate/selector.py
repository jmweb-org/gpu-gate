"""Pure GPU selection logic.

Given a list of :class:`~gpu_gate.models.GpuStatus` and a set of
:class:`~gpu_gate.models.Requirements`, decide which devices to claim.
No NVML, no I/O, no global state, so it can be exercised exhaustively
in unit tests without a GPU present.
"""

from __future__ import annotations

from collections.abc import Iterable

from gpu_gate.models import GpuStatus, Requirements, Selection


class NotEnoughGPUs(Exception):
    """Raised when fewer GPUs meet the requirements than were requested."""

    def __init__(self, requested: int, available: int) -> None:
        self.requested = requested
        self.available = available
        super().__init__(f"requested {requested} GPU(s) but only {available} met the requirements")


def eligible(status: GpuStatus, req: Requirements) -> bool:
    """Return whether a single GPU satisfies the requirements."""

    if req.include is not None and status.index not in req.include:
        return False
    if status.index in req.exclude:
        return False
    if status.memory_free_mb < req.min_free_mb:
        return False
    if status.utilization_pct > req.max_utilization_pct:
        return False
    return True


def rank(statuses: Iterable[GpuStatus]) -> list[GpuStatus]:
    """Order GPUs best-first: most free memory, then lowest utilization.

    Index is the final tie-breaker so the ordering is deterministic.
    """

    return sorted(
        statuses,
        key=lambda s: (-s.memory_free_mb, s.utilization_pct, s.index),
    )


def select(statuses: Iterable[GpuStatus], req: Requirements) -> Selection:
    """Choose ``req.count`` GPUs that satisfy ``req``.

    Raises :class:`NotEnoughGPUs` if not enough eligible devices exist.
    """

    candidates = rank(s for s in statuses if eligible(s, req))
    if len(candidates) < req.count:
        raise NotEnoughGPUs(requested=req.count, available=len(candidates))
    chosen = candidates[: req.count]
    return Selection(indices=tuple(sorted(s.index for s in chosen)))
