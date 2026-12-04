# Supported Operating Systems, Hardware Adaptation, and Fallback Behavior

## 1. Supported Operating Systems & Architectures

| Operating System | Normalized Family | Supported Architectures | Notes |
|---|---|---|---|
| **Windows 10 / 11 / Server** | `windows` | `x86_64` (`AMD64`), `arm64` | Uses `pathlib.Path` (no `/` vs `\` assumptions); supports CPU, NVIDIA CUDA, and DirectML (`onnxruntime`). |
| **Linux (Ubuntu, Debian, RHEL, Alpine, Docker)** | `linux` | `x86_64`, `arm64` (`aarch64`) | Reads `/etc/os-release` and `/proc/meminfo` fallback; supports CPU, NVIDIA CUDA, AMD ROCm, and Intel XPU/OpenVINO. |
| **macOS 13+** | `macos` | `arm64` (Apple Silicon), `x86_64` | Supports CPU and optional Apple Metal Performance Shaders (`mps`) via PyTorch. |

All file paths are constructed through `pathlib.Path` configured via environment variables (`DATA_DIR`, `RESUME_STORAGE_DIR`, `LOG_DIR`).

---

## 2. Dynamic Hardware Profiling (No Fixed Requirements)

At startup (and on demand via `GET /api/v1/system/profile` or `scripts/verify_install.py`), `HardwareProfiler.collect()` inspects:
- **OS & Container Context**: OS family, release, Python version, and container detection (`/.dockerenv` / cgroup).
- **CPU**: Normalized architecture, logical core count, and physical core count (falling back to `os.cpu_count()` if `psutil` is absent).
- **Memory (RAM)**: Total, available, and usage percentage (`psutil.virtual_memory()`, with `/proc/meminfo` stdlib fallback on Linux).
- **Disk Space**: Free and total disk space on the nearest existing ancestor of `RESUME_STORAGE_DIR`.
- **Optional GPU**: Safely probes PyTorch (`cuda`, `rocm`, `mps`, `xpu`), ONNX Runtime (`CUDAExecutionProvider`, `DmlExecutionProvider`, `OpenVINOExecutionProvider`), and `nvidia-smi`.

**No fixed RAM, VRAM, CPU core count, disk size, or resume count is required or assumed.**

---

## 3. Adaptive Resource Manager & Hardware Limitations

`ResourceManager.build_plan(profile, settings)` automatically scales concurrency and batch sizes based on measured free resources:

| Condition | Behavior |
|---|---|
| **Low Available RAM** (`< LOW_MEMORY_THRESHOLD_MB`, default `1536 MB`) or unknown RAM | Activates `low_memory_mode=True`, restricts `worker_concurrency=1`, `ocr_concurrency=1`, `parse_batch_size=1`, `embedding_batch_size=4`. |
| **Moderate RAM** (`1.5 GB – 4 GB` free) | `parse_batch_size=4`, `embedding_batch_size=8`, worker count bounded by `min(cores - 1, avail_ram_mb // 768)`. |
| **High RAM** (`>= 8 GB` free) | `parse_batch_size=16`, `embedding_batch_size=16` (or `32` with `>= 4 GB` GPU VRAM), up to `8` workers. |
| **Low Free Disk Space** (`< 1024 MB` free) | Flags `low_disk_mode=True` so ingestion avoids unnecessary temporary buffering. |
| **Explicit Environment Overrides** | `MAX_WORKERS`, `PARSE_BATCH_SIZE`, `EMBEDDING_BATCH_SIZE`, and `FORCE_CPU=true` allow operators to pin limits manually. |

---

## 4. Mandatory CPU Fallback for Optional GPU Operations

Every GPU-capable AI step (embedding generation, optional reranking, optional ONNX/Paddle OCR) routes through `ai/device.py`:
- `resolve_execution_device()` returns `"cpu"` whenever:
  - No GPU hardware is present,
  - Optional GPU packages (`torch`, `onnxruntime`) are not installed,
  - `ALLOW_GPU=false`, or `FORCE_CPU=true`.
- `run_with_cpu_fallback(gpu_fn, cpu_fn)` wraps GPU execution in a `try/except` block; any CUDA OOM, driver mismatch, or runtime failure logs a warning and transparently retries on CPU without crashing the server or ingestion pipeline.

---

## 5. Graceful Component Fallbacks

| Capability | Preferred Production Backend | Automatic / Zero-Binary Fallback |
|---|---|---|
| **Database** | PostgreSQL 16 + `pgvector` (`infrastructure/docker-compose.yml`) | Local SQLite (`sqlite:///./data/resume_intelligence.db`) when `DATABASE_URL` is unset |
| **GPU Acceleration** | CUDA / ROCm / MPS / DirectML / OpenVINO | CPU-only execution (`execution_device="cpu"`) |
| **OCR Engine** | Tesseract binary (`pytesseract`) | Pure-Python/ONNX `RapidOCR` or graceful skip with warning flag |
| **LLM Inference** | Local `Ollama` / `llama.cpp` | Opt-in cloud (`Gemini`, `Anthropic`, `OpenAI`) or deterministic local keyword mode |

