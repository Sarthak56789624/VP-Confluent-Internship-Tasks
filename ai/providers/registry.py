"""LLM provider registry honoring privacy policy (cloud opt-in)."""
from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError
from ai.providers.base import LLMProvider


class ProviderRegistry:
    """Registers and resolves configured LLM providers."""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, provider: LLMProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str, settings: Settings) -> LLMProvider:
        if name not in self._providers:
            raise KeyError(f"LLM provider '{name}' is not registered.")
        provider = self._providers[name]
        if provider.is_cloud and not settings.allow_cloud_llm:
            raise AuthorizationError(
                f"Cloud LLM provider '{name}' is disabled because ALLOW_CLOUD_LLM=false."
            )
        return provider

    def list_available(self) -> list[str]:
        return sorted(self._providers.keys())

