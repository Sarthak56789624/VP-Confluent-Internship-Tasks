"""Cross-platform OS and hardware capability profiling service."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

try:
    import psutil
except ImportError:  # pragma: no cover - stdlib fallback path tested via mocks
    psutil = None


class OSInfo(BaseModel):
    family: str  # windows | linux | macos | unknown
    system: str
    release: str
    version: str
    distro: Optional[str] = None
    in_container: bool = False
    python_version: str


class CPUInfo(BaseModel):
    architecture: str
    raw_machine: str
    logical_cores: int
    physical_cores: Optional[int] = None


class MemoryInfo(BaseModel):
    total_bytes: int
    available_bytes: int
    used_percent: float

    @property
    def total_mb(self) -> int:
        return self.total_bytes // (1024 * 1024)

    @property
    def available_mb(self) -> int:
        return self.available_bytes // (1024 * 1024)


class DiskInfo(BaseModel):
    path: str
    total_bytes: int
    used_bytes: int
    free_bytes: int

    @property
    def free_mb(self) -> int:
        return self.free_bytes // (1024 * 1024)


class GPUDevice(BaseModel):
    index: int
    name: str
    vendor: str
    vram_total_bytes: Optional[int] = None


class GPUCapabilities(BaseModel):
    available: bool = False
    runtime_available: bool = False
    vendor: str = "none"  # nvidia | amd | apple | intel | none
    backend: str = "cpu"  # cuda | rocm | mps | xpu | directml | openvino | cpu
    devices: list[GPUDevice] = Field(default_factory=list)
    total_vram_bytes: int = 0
    detection_note: str = "No GPU detected; using CPU backend."


class HardwareProfile(BaseModel):
    os: OSInfo
    cpu: CPUInfo
    memory: MemoryInfo
    disk: DiskInfo
    gpu: GPUCapabilities


def normalize_os_family(system_name: str) -> str:
    """Normalize platform.system() into windows | linux | macos | unknown."""
    key = (system_name or "").strip().lower()
    if key == "windows":
        return "windows"
    if key == "linux":
        return "linux"
    if key == "darwin":
        return "macos"
    return "unknown"


def normalize_architecture(machine_name: str) -> str:
    """Normalize CPU architecture names across Windows, macOS, and Linux."""
    key = (machine_name or "").strip().lower()
    mapping = {
        "amd64": "x86_64",
        "x86_64": "x86_64",
        "x64": "x86_64",
        "arm64": "arm64",
        "aarch64": "arm64",
        "i386": "x86",
        "i686": "x86",
        "x86": "x86",
    }
    return mapping.get(key, key or "unknown")


def _read_linux_distro() -> Optional[str]:
    os_release = Path("/etc/os-release")
    if not os_release.is_file():
        return None
    try:
        for line in os_release.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        return None
    return None


def _detect_in_container() -> bool:
    if Path("/.dockerenv").exists():
        return True
    cgroup = Path("/proc/1/cgroup")
    if cgroup.is_file():
        try:
            text = cgroup.read_text(encoding="utf-8", errors="ignore")
            return any(token in text for token in ("docker", "kubepods", "containerd", "lxc"))
        except OSError:
            return False
    return False


def detect_os_info() -> OSInfo:
    """Detect current operating system and runtime environment."""
    raw_system = platform.system()
    family = normalize_os_family(raw_system)
    distro = _read_linux_distro() if family == "linux" else None
    return OSInfo(
        family=family,
        system=raw_system,
        release=platform.release(),
        version=platform.version(),
        distro=distro,
        in_container=_detect_in_container(),
        python_version=platform.python_version(),
    )


def detect_cpu_info() -> CPUInfo:
    """Detect CPU architecture and available logical/physical core counts."""
    raw_machine = platform.machine()
    logical = (psutil.cpu_count(logical=True) if psutil else None) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) if psutil else None
    return CPUInfo(
        architecture=normalize_architecture(raw_machine),
        raw_machine=raw_machine,
        logical_cores=max(1, int(logical)),
        physical_cores=int(physical) if physical else None,
    )


def _stdlib_memory_fallback() -> MemoryInfo:
    """Fallback RAM detection if psutil is unavailable."""
    if normalize_os_family(platform.system()) == "linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        values[parts[0]] = int(num) * 1024
            total = values.get("MemTotal", 0)
            avail = values.get("MemAvailable", values.get("MemFree", 0))
            if total > 0:
                used_pct = round(((total - avail) / total) * 100, 1)
                return MemoryInfo(total_bytes=total, available_bytes=avail, used_percent=used_pct)
    # Safe minimal unknown fallback (0 indicates unknown without hardcoding assumptions)
    return MemoryInfo(total_bytes=0, available_bytes=0, used_percent=0.0)


def detect_memory_info() -> MemoryInfo:
    """Detect total and currently available system RAM."""
    if psutil is not None:
        vm = psutil.virtual_memory()
        return MemoryInfo(
            total_bytes=int(vm.total),
            available_bytes=int(vm.available),
            used_percent=float(vm.percent),
        )
    return _stdlib_memory_fallback()


def detect_disk_info(target_path: Optional[Path] = None) -> DiskInfo:
    """Detect disk usage for the nearest existing ancestor of target_path."""
    candidate = Path(target_path or Path.cwd()).resolve()
    probe = candidate
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return DiskInfo(
        path=str(probe),
        total_bytes=int(usage.total),
        used_bytes=int(usage.used),
        free_bytes=int(usage.free),
    )


def _probe_nvidia_smi() -> Optional[GPUCapabilities]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
    except Exception:
        return None
    devices: list[GPUDevice] = []
    total_vram = 0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            idx = int(parts[0]) if parts[0].isdigit() else len(devices)
            vram = int(float(parts[2])) * 1024 * 1024 if parts[2].replace(".", "", 1).isdigit() else 0
            total_vram += vram
            devices.append(GPUDevice(index=idx, name=parts[1], vendor="nvidia", vram_total_bytes=vram))
    if not devices:
        return None
    return GPUCapabilities(
        available=True,
        runtime_available=False,
        vendor="nvidia",
        backend="cuda",
        devices=devices,
        total_vram_bytes=total_vram,
        detection_note="Detected NVIDIA GPU hardware via nvidia-smi (no Python GPU runtime installed yet).",
    )


def _probe_torch_gpu() -> Optional[GPUCapabilities]:
    try:
        import torch  # type: ignore
    except ImportError:
        return None

    if torch.cuda.is_available():
        is_rocm = bool(getattr(torch.version, "hip", None))
        vendor = "amd" if is_rocm else "nvidia"
        backend = "rocm" if is_rocm else "cuda"
        devices: list[GPUDevice] = []
        total_vram = 0
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram = int(getattr(props, "total_memory", 0))
            total_vram += vram
            devices.append(
                GPUDevice(index=idx, name=str(props.name), vendor=vendor, vram_total_bytes=vram)
            )
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor=vendor,
            backend=backend,
            devices=devices,
            total_vram_bytes=total_vram,
            detection_note=f"Detected {vendor.upper()} GPU via PyTorch ({backend}).",
        )

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor="apple",
            backend="mps",
            devices=[GPUDevice(index=0, name="Apple Silicon GPU (MPS)", vendor="apple")],
            total_vram_bytes=0,
            detection_note="Detected Apple Silicon GPU via PyTorch MPS.",
        )

    xpu_backend = getattr(torch, "xpu", None)
    if xpu_backend is not None and xpu_backend.is_available():
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor="intel",
            backend="xpu",
            devices=[GPUDevice(index=0, name="Intel XPU", vendor="intel")],
            total_vram_bytes=0,
            detection_note="Detected Intel GPU via PyTorch XPU.",
        )
    return None


def _probe_onnxruntime_gpu() -> Optional[GPUCapabilities]:
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError:
        return None
    providers = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in providers:
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor="nvidia",
            backend="cuda",
            devices=[GPUDevice(index=0, name="ONNX Runtime CUDA", vendor="nvidia")],
            detection_note="Detected NVIDIA GPU via ONNX Runtime.",
        )
    if "DmlExecutionProvider" in providers:
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor="directml",
            backend="directml",
            devices=[GPUDevice(index=0, name="DirectML GPU (NVIDIA/AMD/Intel)", vendor="directml")],
            detection_note="Detected DirectML GPU via ONNX Runtime.",
        )
    if "OpenVINOExecutionProvider" in providers:
        return GPUCapabilities(
            available=True,
            runtime_available=True,
            vendor="intel",
            backend="openvino",
            devices=[GPUDevice(index=0, name="Intel OpenVINO", vendor="intel")],
            detection_note="Detected Intel OpenVINO runtime.",
        )
    return None


def detect_gpu_info() -> GPUCapabilities:
    """Detect optional GPU accelerators with safe CPU fallback."""
    for probe in (_probe_torch_gpu, _probe_onnxruntime_gpu, _probe_nvidia_smi):
        result = probe()
        if result is not None:
            return result
    return GPUCapabilities(
        available=False,
        vendor="none",
        backend="cpu",
        devices=[],
        total_vram_bytes=0,
        detection_note="No supported GPU accelerator detected; CPU fallback active.",
    )


class HardwareProfiler:
    """Service that inspects OS, CPU, RAM, disk, and optional GPU capabilities."""

    @staticmethod
    def collect(storage_path: Optional[Path] = None) -> HardwareProfile:
        return HardwareProfile(
            os=detect_os_info(),
            cpu=detect_cpu_info(),
            memory=detect_memory_info(),
            disk=detect_disk_info(storage_path),
            gpu=detect_gpu_info(),
        )
