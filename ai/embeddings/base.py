"""Abstract embedding provider interface with batching and CPU fallback support."""
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Contract for local (Sentence-Transformers / FastEmbed) and optional cloud embeddings."""

    model_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str], *, batch_size: int = 8) -> list[list[float]]:
        """Encode a list of texts into fixed-dimension vectors."""

