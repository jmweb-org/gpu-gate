"""Cooperative, host-local locks so two gpu-gate runs do not grab the same
just-freed card.

A lock is a small file under a shared directory (``$GPU_GATE_LOCK_DIR`` or a
per-user default). Holding the lock means "I am about to use this GPU";
selection skips devices whose lock is currently held by a live process.
The scheme is advisory: it only coordinates other gpu-gate callers, not
arbitrary CUDA programs.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock, Timeout


def lock_dir() -> Path:
    env = os.environ.get("GPU_GATE_LOCK_DIR")
    if env:
        path = Path(env)
    else:
        base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        path = Path(base) / "gpu-gate-locks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _lock_path(index: int) -> Path:
    return lock_dir() / f"gpu{index}.lock"


def is_locked(index: int) -> bool:
    """Return whether GPU ``index`` is currently claimed by another caller."""

    lock = FileLock(str(_lock_path(index)), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return True
    else:
        lock.release()
        return False


class GpuClaim:
    """Hold locks for a set of GPU indices for the lifetime of the context."""

    def __init__(self, indices: tuple[int, ...]) -> None:
        self.indices = indices
        self._stack: ExitStack | None = None

    def __enter__(self) -> GpuClaim:
        stack = ExitStack()
        try:
            for index in self.indices:
                lock = FileLock(str(_lock_path(index)), timeout=0)
                lock.acquire()
                stack.callback(lock.release)
        except Timeout:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, *exc: object) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None
