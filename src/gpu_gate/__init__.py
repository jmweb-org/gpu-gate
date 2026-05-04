"""gpu-gate: wait for a free GPU, claim it, and run a command on it."""

from gpu_gate.models import GpuStatus, Requirements, Selection
from gpu_gate.selector import NotEnoughGPUs, select

__version__ = "0.1.0"

__all__ = [
    "GpuStatus",
    "NotEnoughGPUs",
    "Requirements",
    "Selection",
    "__version__",
    "select",
]
