"""Abstract base interface for configurable local and cloud LLM providers."""
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Unified provider contract implemented by Ollama, Gemini, Anthropic, and OpenAI adapters."""

    name: str
    is_cloud: bool = False

    @abstractmethod
    def generate_json(self, prompt: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate a structured JSON response for a prompt."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the provider is reachable and configured."""

