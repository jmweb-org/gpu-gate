from __future__ import annotations

from collections.abc import Sequence

import pytest

from gpu_gate.models import GpuStatus
from gpu_gate.probe import Probe


class FakeProbe(Probe):
    """A scripted probe that returns a fixed set of GPUs, or a sequence of
    snapshots to emulate the state changing across polls.
    """

    def __init__(self, snapshots: Sequence[Sequence[GpuStatus]]):
        self._snapshots = [list(s) for s in snapshots]
        self.calls = 0

    def query(self) -> list[GpuStatus]:
        snapshot = self._snapshots[min(self.calls, len(self._snapshots) - 1)]
        self.calls += 1
        return list(snapshot)


def gpu(
    index: int,
    *,
    name: str = "Fake RTX",
    total: int = 24000,
    used: int = 0,
    util: int = 0,
) -> GpuStatus:
    return GpuStatus(
        index=index,
        name=name,
        uuid=f"GPU-fake-{index}",
        memory_total_mb=total,
        memory_used_mb=used,
        utilization_pct=util,
    )


@pytest.fixture
def make_gpu():
    return gpu


@pytest.fixture
def isolated_lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_GATE_LOCK_DIR", str(tmp_path / "locks"))
    return tmp_path / "locks"
