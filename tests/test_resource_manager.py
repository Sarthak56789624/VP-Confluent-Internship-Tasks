from ai.device import resolve_execution_device, run_with_cpu_fallback
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError
from backend.core.hardware import (
    CPUInfo,
    DiskInfo,
    GPUCapabilities,
    GPUDevice,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
)
from backend.core.resources import ResourceManager
import pytest


def _make_profile(
    *,
    cores=4,
    avail_mb=8192,
    free_disk_mb=20000,
    gpu_avail=False,
    gpu_runtime=False,
    gpu_backend="cpu",
    vram_gb=0,
):
    total_mb = max(avail_mb, 8192)
    return HardwareProfile(
        os=OSInfo(family="linux", system="Linux", release="6.8", version="1", python_version="3.12.0"),
        cpu=CPUInfo(architecture="x86_64", raw_machine="x86_64", logical_cores=cores, physical_cores=max(1, cores // 2)),
        memory=MemoryInfo(
            total_bytes=total_mb * 1024 * 1024,
            available_bytes=avail_mb * 1024 * 1024,
            used_percent=50.0,
        ),
        disk=DiskInfo(
            path="/tmp",
            total_bytes=100_000 * 1024 * 1024,
            used_bytes=50_000 * 1024 * 1024,
            free_bytes=free_disk_mb * 1024 * 1024,
        ),
        gpu=GPUCapabilities(
            available=gpu_avail,
            runtime_available=gpu_runtime,
            vendor="nvidia" if gpu_avail else "none",
            backend=gpu_backend,
            devices=[GPUDevice(index=0, name="Mock GPU", vendor="nvidia")] if gpu_avail else [],
            total_vram_bytes=vram_gb * 1024**3,
        ),
    )


def test_resource_manager_scales_down_on_constrained_hardware():
    profile = _make_profile(cores=1, avail_mb=512, free_disk_mb=500, gpu_avail=False)
    settings = Settings(_env_file=None)
    plan = ResourceManager.build_plan(profile, settings)

    assert plan.execution_device == "cpu"
    assert plan.low_memory_mode is True
    assert plan.low_disk_mode is True
    assert plan.worker_concurrency == 1
    assert plan.parse_batch_size == 1
    assert plan.embedding_batch_size == 4


def test_resource_manager_respects_force_cpu_even_when_gpu_exists():
    profile = _make_profile(cores=16, avail_mb=16384, gpu_avail=True, gpu_runtime=True, gpu_backend="cuda", vram_gb=8)
    settings = Settings(_env_file=None, force_cpu=True)
    plan = ResourceManager.build_plan(profile, settings)

    assert plan.execution_device == "cpu"
    assert resolve_execution_device(profile, force_cpu=True) == "cpu"
    assert plan.worker_concurrency >= 2


def test_resource_manager_falls_back_to_cpu_when_gpu_runtime_missing():
    profile = _make_profile(cores=8, avail_mb=8192, gpu_avail=True, gpu_runtime=False, gpu_backend="cuda", vram_gb=8)
    settings = Settings(_env_file=None)
    plan = ResourceManager.build_plan(profile, settings)

    assert plan.execution_device == "cpu"
    assert resolve_execution_device(profile) == "cpu"
    assert any("no GPU Python runtime" in reason for reason in plan.throttle_reasons)


def test_run_with_cpu_fallback_recovers_from_gpu_failure():
    def broken_gpu():
        raise RuntimeError("CUDA out of memory")

    result, used_device = run_with_cpu_fallback(broken_gpu, lambda: "cpu_ok", device="cuda", operation_name="embed")
    assert result == "cpu_ok"
    assert used_device == "cpu"


class _DummyCloudProvider(LLMProvider):
    name = "dummy_cloud"
    is_cloud = True

    def generate_json(self, prompt: str, *, schema=None):
        return {}

    def health_check(self) -> bool:
        return True


def test_provider_registry_blocks_cloud_when_opt_in_disabled():
    reg = ProviderRegistry()
    reg.register(_DummyCloudProvider())

    with pytest.raises(AuthorizationError):
        reg.get("dummy_cloud", Settings(_env_file=None, allow_cloud_llm=False))

    provider = reg.get("dummy_cloud", Settings(_env_file=None, allow_cloud_llm=True))
    assert provider.name == "dummy_cloud"
