"""Read GPU state from the system.

The real implementation talks to NVIDIA's NVML through ``pynvml``. NVML is
imported lazily so the package installs and imports on machines without a
driver; the dependency only matters when you actually probe hardware.
"""

from __future__ import annotations

from typing import Protocol

from gpu_gate.models import GpuStatus


class Probe(Protocol):
    """Anything that can report the current state of the local GPUs."""

    def query(self) -> list[GpuStatus]: ...


class ProbeError(RuntimeError):
    """Raised when GPU state cannot be read."""


class NvmlProbe:
    """Query local NVIDIA GPUs via NVML.

    A single instance keeps NVML initialized between calls; use it as a
    context manager (or call :meth:`close`) to release the handle.
    """

    def __init__(self) -> None:
        self._nvml = None

    def _ensure_init(self):
        if self._nvml is not None:
            return self._nvml
        try:
            import pynvml
        except ImportError as exc:  # pragma: no cover - import guard
            raise ProbeError(
                "pynvml is not installed; install gpu-gate with its default "
                "dependencies to read GPU state"
            ) from exc
        try:
            pynvml.nvmlInit()
        except Exception as exc:  # pragma: no cover - needs a driver
            raise ProbeError("could not initialize NVML; is an NVIDIA driver present?") from exc
        self._nvml = pynvml
        return pynvml

    def query(self) -> list[GpuStatus]:
        pynvml = self._ensure_init()
        out: list[GpuStatus] = []
        count = pynvml.nvmlDeviceGetCount()
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            out.append(
                GpuStatus(
                    index=index,
                    name=_as_text(pynvml.nvmlDeviceGetName(handle)),
                    uuid=_as_text(pynvml.nvmlDeviceGetUUID(handle)),
                    memory_total_mb=int(mem.total // (1024 * 1024)),
                    memory_used_mb=int(mem.used // (1024 * 1024)),
                    utilization_pct=int(util.gpu),
                )
            )
        return out

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            finally:
                self._nvml = None

    def __enter__(self) -> NvmlProbe:
        self._ensure_init()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _as_text(value: object) -> str:
    """NVML returns ``bytes`` on some versions and ``str`` on others."""

    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)
