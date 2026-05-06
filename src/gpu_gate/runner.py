"""Wait for eligible GPUs, claim them, and hand control to the command.

The wait loop takes its clock and sleep function as arguments so tests can
drive timeouts deterministically without real delays.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from gpu_gate.lock import GpuClaim, is_locked
from gpu_gate.models import GpuStatus, Requirements, Selection
from gpu_gate.probe import Probe
from gpu_gate.selector import NotEnoughGPUs, select

Clock = Callable[[], float]
Sleep = Callable[[float], None]


class WaitTimeout(Exception):
    """Raised when no eligible GPU appeared before the deadline."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        super().__init__(f"timed out after {seconds:g}s waiting for a free GPU")


@dataclass(frozen=True, slots=True)
class WaitConfig:
    requirements: Requirements
    poll_interval: float = 5.0
    timeout: float | None = None
    respect_locks: bool = True


def _without_locked(statuses: Sequence[GpuStatus]) -> list[GpuStatus]:
    return [s for s in statuses if not is_locked(s.index)]


def wait_for_selection(
    probe: Probe,
    config: WaitConfig,
    *,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
    on_wait: Callable[[NotEnoughGPUs], None] | None = None,
) -> Selection:
    """Poll ``probe`` until ``config.requirements`` can be met, then return it.

    Raises :class:`WaitTimeout` if a timeout is set and elapses first.
    """

    start = clock()
    while True:
        statuses = probe.query()
        if config.respect_locks:
            statuses = _without_locked(statuses)
        try:
            return select(statuses, config.requirements)
        except NotEnoughGPUs as exc:
            if on_wait is not None:
                on_wait(exc)
            if config.timeout is not None and clock() - start >= config.timeout:
                raise WaitTimeout(config.timeout) from exc
            sleep(config.poll_interval)


def build_child_env(selection: Selection, base: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment with ``CUDA_VISIBLE_DEVICES`` set to the choice."""

    env = dict(os.environ if base is None else base)
    env["CUDA_VISIBLE_DEVICES"] = selection.cuda_visible_devices
    return env


def run_with_gpus(
    probe: Probe,
    config: WaitConfig,
    command: Sequence[str],
    *,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
    exec_fn: Callable[[Sequence[str], dict[str, str]], int] | None = None,
    on_wait: Callable[[NotEnoughGPUs], None] | None = None,
) -> int:
    """Wait for GPUs, claim them, and run ``command``. Returns its exit code."""

    if not command:
        raise ValueError("command must not be empty")
    selection = wait_for_selection(probe, config, clock=clock, sleep=sleep, on_wait=on_wait)
    runner = exec_fn or _spawn
    with GpuClaim(selection.indices):
        env = build_child_env(selection)
        return runner(command, env)


def _spawn(command: Sequence[str], env: dict[str, str]) -> int:
    import subprocess

    try:
        completed = subprocess.run(list(command), env=env, check=False)  # noqa: S603
    except FileNotFoundError:
        print(f"gpu-gate: command not found: {command[0]}", file=sys.stderr)
        return 127
    return completed.returncode
