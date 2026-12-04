import platform
from pathlib import Path

from backend.core import hardware


def test_normalize_os_family():
    assert hardware.normalize_os_family("Windows") == "windows"
    assert hardware.normalize_os_family("Linux") == "linux"
    assert hardware.normalize_os_family("Darwin") == "macos"
    assert hardware.normalize_os_family("FreeBSD") == "unknown"


def test_normalize_architecture():
    assert hardware.normalize_architecture("AMD64") == "x86_64"
    assert hardware.normalize_architecture("x86_64") == "x86_64"
    assert hardware.normalize_architecture("arm64") == "arm64"
    assert hardware.normalize_architecture("aarch64") == "arm64"
    assert hardware.normalize_architecture("i686") == "x86"


def test_detect_os_info_handles_windows_linux_macos(monkeypatch):
    for raw_sys, expected in [("Windows", "windows"), ("Linux", "linux"), ("Darwin", "macos")]:
        monkeypatch.setattr(platform, "system", lambda s=raw_sys: s)
        monkeypatch.setattr(platform, "release", lambda: "10.0")
        monkeypatch.setattr(platform, "version", lambda: "1.0")
        monkeypatch.setattr(hardware, "_read_linux_distro", lambda: "Ubuntu 24.04 LTS")
        info = hardware.detect_os_info()
        assert info.family == expected
        if expected == "linux":
            assert info.distro == "Ubuntu 24.04 LTS"
        else:
            assert info.distro is None


def test_detect_disk_info_falls_back_to_existing_ancestor(tmp_path):
    missing_nested = tmp_path / "nonexistent" / "sub" / "resumes"
    disk = hardware.detect_disk_info(missing_nested)
    assert Path(disk.path).exists()
    assert disk.total_bytes > 0
    assert disk.free_bytes >= 0

