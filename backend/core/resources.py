"""Adaptive resource manager that selects safe concurrency and batch sizes."""
from __future__ import annotations

from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.core.hardware import HardwareProfile


class ResourcePlan(BaseModel):
    execution_device: str
    worker_concurrency: int
    ocr_concurrency: int
    parse_batch_size: int
    embedding_batch_size: int
    low_memory_mode: bool
    low_disk_mode: bool
    throttle_reasons: list[str] = Field(default_factory=list)


class ResourceManager:
    """Computes safe execution parameters without imposing fixed hardware minimums."""

    @staticmethod
    def build_plan(profile: HardwareProfile, settings: Settings) -> ResourcePlan:
        reasons: list[str] = []

        avail_ram_mb = profile.memory.available_mb
        free_disk_mb = profile.disk.free_mb
        cores = max(1, profile.cpu.logical_cores)

        # Device selection with mandatory CPU fallback
        if settings.force_cpu:
            device = "cpu"
            reasons.append("FORCE_CPU=true: running on CPU backend.")
        elif settings.allow_gpu and profile.gpu.available and profile.gpu.runtime_available:
            device = profile.gpu.backend
            reasons.append(f"Optional GPU enabled: using {device} ({profile.gpu.vendor}).")
        elif settings.allow_gpu and profile.gpu.available and not profile.gpu.runtime_available:
            device = "cpu"
            reasons.append(
                f"GPU hardware detected ({profile.gpu.vendor}), but no GPU Python runtime installed; "
                "using CPU fallback."
            )
        else:
            device = "cpu"
            reasons.append("No GPU available or disabled: using CPU fallback.")

        # Low-memory / low-disk safety detection (handles 0/unknown memory gracefully)
        low_memory = avail_ram_mb > 0 and avail_ram_mb < settings.low_memory_threshold_mb
        low_disk = free_disk_mb < 1024

        # Worker concurrency: reserve 1 core on multi-core hosts, bound by ~768 MB per worker
        cpu_budget = max(1, cores - 1) if cores > 2 else 1
        if avail_ram_mb > 0:
            ram_budget = max(1, avail_ram_mb // 768)
            safe_workers = max(1, min(cpu_budget, ram_budget, 8))
        else:
            safe_workers = 1
            reasons.append("Available RAM unknown: defaulting worker concurrency to 1.")

        if low_memory:
            safe_workers = 1
            reasons.append(
                f"Low available RAM ({avail_ram_mb} MB < {settings.low_memory_threshold_mb} MB): "
                "throttled to single-worker low-memory mode."
            )

        if low_disk:
            reasons.append(
                f"Low free disk space ({free_disk_mb} MB < 1024 MB): minimal batch buffering active."
            )

        # Parse batch size (number of documents pulled per queue tick)
        if avail_ram_mb == 0 or low_memory:
            safe_parse_batch = 1
        elif avail_ram_mb < 4096:
            safe_parse_batch = 4
        elif avail_ram_mb < 8192:
            safe_parse_batch = 8
        else:
            safe_parse_batch = 16

        # Embedding batch size (chunk count per model forward pass)
        if device != "cpu" and profile.gpu.total_vram_bytes >= 4 * 1024**3 and not low_memory:
            safe_embed_batch = 32
        elif avail_ram_mb >= 4096 and not low_memory:
            safe_embed_batch = 16
        elif avail_ram_mb >= 1536:
            safe_embed_batch = 8
        else:
            safe_embed_batch = 4

        ocr_workers = 1 if low_memory else max(1, safe_workers // 2)

        # Apply explicit user overrides cleanly
        if settings.max_workers is not None:
            safe_workers = max(1, settings.max_workers)
            reasons.append(f"Applied MAX_WORKERS={safe_workers} override.")
        if settings.parse_batch_size is not None:
            safe_parse_batch = max(1, settings.parse_batch_size)
            reasons.append(f"Applied PARSE_BATCH_SIZE={safe_parse_batch} override.")
        if settings.embedding_batch_size is not None:
            safe_embed_batch = max(1, settings.embedding_batch_size)
            reasons.append(f"Applied EMBEDDING_BATCH_SIZE={safe_embed_batch} override.")

        return ResourcePlan(
            execution_device=device,
            worker_concurrency=safe_workers,
            ocr_concurrency=ocr_workers,
            parse_batch_size=safe_parse_batch,
            embedding_batch_size=safe_embed_batch,
            low_memory_mode=low_memory,
            low_disk_mode=low_disk,
            throttle_reasons=reasons,
        )
