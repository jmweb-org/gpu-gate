from __future__ import annotations

import pytest
from tests.conftest import FakeProbe, gpu

from gpu_gate.models import Requirements, Selection
from gpu_gate.runner import (
    WaitConfig,
    WaitTimeout,
    build_child_env,
    run_with_gpus,
    wait_for_selection,
)


class FakeClock:
    """A monotonic clock advanced explicitly by the sleep callback."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_returns_immediately_when_gpu_is_free(isolated_lock_dir):
    probe = FakeProbe([[gpu(0, used=0)]])
    config = WaitConfig(requirements=Requirements(count=1))
    selection = wait_for_selection(probe, config)
    assert selection.indices == (0,)
    assert probe.calls == 1


def test_wait_polls_until_a_gpu_frees_up(isolated_lock_dir):
    clock = FakeClock()
    probe = FakeProbe(
        [
            [gpu(0, used=24000)],  # busy
            [gpu(0, used=24000)],  # still busy
            [gpu(0, used=0)],  # free
        ]
    )
    config = WaitConfig(requirements=Requirements(count=1, min_free_mb=8000), poll_interval=5.0)
    selection = wait_for_selection(probe, config, clock=clock, sleep=clock.sleep)
    assert selection.indices == (0,)
    assert probe.calls == 3
    assert clock.now == pytest.approx(10.0)


def test_wait_times_out(isolated_lock_dir):
    clock = FakeClock()
    probe = FakeProbe([[gpu(0, used=24000)]])
    config = WaitConfig(
        requirements=Requirements(count=1, min_free_mb=8000),
        poll_interval=5.0,
        timeout=10.0,
    )
    with pytest.raises(WaitTimeout):
        wait_for_selection(probe, config, clock=clock, sleep=clock.sleep)


def test_wait_skips_locked_gpus(isolated_lock_dir):
    from gpu_gate.lock import GpuClaim

    clock = FakeClock()
    probe = FakeProbe([[gpu(0, used=0), gpu(1, used=0)]])
    config = WaitConfig(requirements=Requirements(count=1))
    with GpuClaim((0,)):
        selection = wait_for_selection(probe, config, clock=clock, sleep=clock.sleep)
    assert selection.indices == (1,)


def test_build_child_env_sets_cuda_visible_devices():
    env = build_child_env(Selection((1, 3)), base={"PATH": "/usr/bin"})
    assert env["CUDA_VISIBLE_DEVICES"] == "1,3"
    assert env["PATH"] == "/usr/bin"


def test_run_with_gpus_passes_env_and_returns_code(isolated_lock_dir):
    probe = FakeProbe([[gpu(0, used=0)]])
    config = WaitConfig(requirements=Requirements(count=1))
    seen: dict[str, str] = {}

    def fake_exec(command, env):
        seen.update(env)
        assert command == ["python", "train.py"]
        return 0

    code = run_with_gpus(probe, config, ["python", "train.py"], exec_fn=fake_exec)
    assert code == 0
    assert seen["CUDA_VISIBLE_DEVICES"] == "0"


def test_run_with_gpus_rejects_empty_command(isolated_lock_dir):
    probe = FakeProbe([[gpu(0, used=0)]])
    config = WaitConfig(requirements=Requirements(count=1))
    with pytest.raises(ValueError):
        run_with_gpus(probe, config, [])
