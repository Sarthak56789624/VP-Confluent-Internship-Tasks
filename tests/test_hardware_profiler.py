import builtins
from types import SimpleNamespace

from backend.core import hardware


def test_hardware_profiler_collect_returns_valid_profile(tmp_path):
    profile = hardware.HardwareProfiler.collect(tmp_path)
    assert profile.os.family in {"windows", "linux", "macos", "unknown"}
    assert profile.cpu.logical_cores >= 1
    assert profile.memory.total_bytes >= 0
    assert profile.disk.total_bytes > 0
    assert profile.gpu.backend in {"cpu", "cuda", "rocm", "mps", "xpu", "directml", "openvino"}


def test_memory_detection_stdlib_fallback_when_psutil_missing(monkeypatch):
    monkeypatch.setattr(hardware, "psutil", None)
    mem = hardware.detect_memory_info()
    assert mem.total_bytes >= 0
    assert mem.available_bytes >= 0


def test_gpu_detection_falls_back_to_cpu_when_no_accelerators(monkeypatch):
    monkeypatch.setattr(hardware, "_probe_torch_gpu", lambda: None)
    monkeypatch.setattr(hardware, "_probe_onnxruntime_gpu", lambda: None)
    monkeypatch.setattr(hardware, "_probe_nvidia_smi", lambda: None)

    gpu = hardware.detect_gpu_info()
    assert gpu.available is False
    assert gpu.vendor == "none"
    assert gpu.backend == "cpu"


def test_gpu_detection_supports_nvidia_via_nvidia_smi(monkeypatch):
    monkeypatch.setattr(hardware, "_probe_torch_gpu", lambda: None)
    monkeypatch.setattr(hardware, "_probe_onnxruntime_gpu", lambda: None)
    monkeypatch.setattr(hardware.shutil, "which", lambda cmd: "nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(
        hardware.subprocess,
        "check_output",
        lambda *_a, **_kw: "0, NVIDIA RTX 4070, 12288\n",
    )

    gpu = hardware.detect_gpu_info()
    assert gpu.available is True
    assert gpu.runtime_available is False
    assert gpu.vendor == "nvidia"
    assert gpu.backend == "cuda"
    assert len(gpu.devices) == 1
    assert gpu.total_vram_bytes == 12288 * 1024 * 1024


def test_torch_probe_handles_missing_torch_cleanly(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert hardware._probe_torch_gpu() is None
