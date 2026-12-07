"""Configurable embedding providers with CPU-only support and dimension validation."""
from __future__ import annotations

import hashlib
import math
import re
import threading
from typing import Any, Optional

from ai.device import resolve_execution_device, run_with_cpu_fallback
from ai.embeddings.base import EmbeddingProvider
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AIProviderError
from backend.core.logging import get_logger

logger = get_logger(__name__)


def validate_embedding_dimensions(vectors: list[list[float]], expected_dim: int) -> list[list[float]]:
    """Verify every embedding vector matches expected_dim and contains finite floats."""
    if expected_dim <= 0:
        raise AIProviderError(f"Invalid embedding dimension {expected_dim}; must be > 0.")
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise AIProviderError(
                f"Embedding dimension mismatch at index {idx}: expected {expected_dim}, got {len(vec)}."
            )
        if any(not math.isfinite(float(v)) for v in vec):
            raise AIProviderError(f"Non-finite value detected in embedding vector at index {idx}.")
    return vectors


class HashingEmbeddingProvider(EmbeddingProvider):
    """Lightweight deterministic CPU-only embedding provider (zero external model downloads)."""

    def __init__(
        self,
        *,
        model_name: str = "local-hash-v1",
        model_version: str = "v1",
        dimension: int = 384,
    ) -> None:
        if dimension <= 0:
            raise AIProviderError(f"Invalid embedding dimension: {dimension}")
        self.model_name = model_name
        self.model_version = model_version
        self.dimension = dimension

    def _encode_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-zA-Z0-9+#.]{2,}", text.lower())
        features: list[str] = list(tokens)
        # Add character 3-grams for morphological/partial matching
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"3g:{tok[i : i + 3]}")

        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 if not feat.startswith("3g:") else 0.35
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: list[str], *, batch_size: int = 8) -> list[list[float]]:
        if not texts:
            return []
        step = max(1, batch_size)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), step):
            for text in texts[i : i + step]:
                vectors.append(self._encode_single(text))
        return validate_embedding_dimensions(vectors, self.dimension)


_PROVIDER_LOCK = threading.Lock()
_ST_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_PROVIDER_CACHE: dict[tuple[Any, ...], EmbeddingProvider] = {}


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Sentence-Transformers provider with automatic GPU->CPU fallback and dimension validation."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        model_version: str = "v1",
        expected_dimension: int = 384,
        allow_gpu: bool = True,
        force_cpu: bool = False,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise AIProviderError("sentence-transformers package is not installed.") from exc

        self.model_name = model_name
        self.model_version = model_version
        self.dimension = expected_dimension
        self._cls = SentenceTransformer
        self._device = resolve_execution_device(allow_gpu=allow_gpu, force_cpu=force_cpu)
        self._model = None

    def _load(self, device: str):
        cache_key = (self.model_name, device)
        with _PROVIDER_LOCK:
            cached = _ST_MODEL_CACHE.get(cache_key)
            if cached is None:
                cached = self._cls(self.model_name, device=device)
                _ST_MODEL_CACHE[cache_key] = cached
            return cached

    def embed_texts(self, texts: list[str], *, batch_size: int = 8) -> list[list[float]]:
        if not texts:
            return []

        def _run_on(dev: str) -> list[list[float]]:
            model = self._load(dev)
            arr = model.encode(texts, batch_size=max(1, batch_size), normalize_embeddings=True)
            return [[float(x) for x in row] for row in arr]

        vectors, used_dev = run_with_cpu_fallback(
            lambda: _run_on(self._device),
            lambda: _run_on("cpu"),
            device=self._device,
            operation_name="sentence_transformers_embed",
        )
        self._device = used_dev
        return validate_embedding_dimensions(vectors, self.dimension)


def build_embedding_provider(settings: Optional[Settings] = None) -> EmbeddingProvider:
    """Resolve and cache the configured embedding provider with safe CPU fallback."""
    cfg = settings or get_settings()
    choice = cfg.embedding_provider
    cache_key = (
        choice,
        cfg.embedding_model,
        cfg.embedding_model_version,
        cfg.embedding_dimension,
        cfg.allow_gpu,
        cfg.force_cpu,
    )
    with _PROVIDER_LOCK:
        cached = _PROVIDER_CACHE.get(cache_key)
        if cached is not None:
            return cached

    provider: Optional[EmbeddingProvider] = None
    if choice in ("auto", "sentence_transformers"):
        try:
            provider = SentenceTransformerEmbeddingProvider(
                model_name=cfg.embedding_model,
                model_version=cfg.embedding_model_version,
                expected_dimension=cfg.embedding_dimension,
                allow_gpu=cfg.allow_gpu,
                force_cpu=cfg.force_cpu,
            )
        except AIProviderError:
            if choice == "sentence_transformers":
                raise
            logger.info("sentence-transformers unavailable; using CPU HashingEmbeddingProvider.")

    if provider is None:
        provider = HashingEmbeddingProvider(
            model_name=cfg.embedding_model if cfg.embedding_provider == "hashing" else f"hash:{cfg.embedding_model}",
            model_version=cfg.embedding_model_version,
            dimension=cfg.embedding_dimension,
        )

    with _PROVIDER_LOCK:
        _PROVIDER_CACHE[cache_key] = provider
    return provider

