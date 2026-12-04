"""Compute device selection and automatic CPU fallback for optional GPU operations."""
from collections.abc import Callable
from typing import Optional, TypeVar

from backend.core.hardware import HardwareProfile, HardwareProfiler
from backend.core.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T")


def resolve_execution_device(
    profile: Optional[HardwareProfile] = None,
    *,
    allow_gpu: bool = True,
    force_cpu: bool = False,
) -> str:
    """Resolve safe execution device, defaulting to 'cpu' when no GPU runtime is usable."""
    if force_cpu or not allow_gpu:
        return "cpu"
    hw = profile or HardwareProfiler.collect()
    if hw.gpu.available and hw.gpu.runtime_available and hw.gpu.backend:
        return hw.gpu.backend
    return "cpu"


def run_with_cpu_fallback(
    gpu_fn: Callable[[], T],
    cpu_fn: Callable[[], T],
    *,
    device: Optional[str] = None,
    operation_name: str = "ai_operation",
) -> tuple[T, str]:
    """Execute on GPU when requested and available, falling back to CPU on any failure."""
    chosen = device or resolve_execution_device()
    if chosen == "cpu":
        return cpu_fn(), "cpu"
    try:
        return gpu_fn(), chosen
    except Exception as exc:
        logger.warning(
            "Operation '%s' failed on device '%s' (%s); falling back to CPU.",
            operation_name,
            chosen,
            exc,
        )
        return cpu_fn(), "cpu"
