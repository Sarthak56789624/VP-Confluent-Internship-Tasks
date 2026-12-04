"""Centralized structured LLM client wrapping ProviderRegistry with retries and fallback."""
from __future__ import annotations

import time
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from ai.providers.adapters import build_default_registry
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AIProviderError, AuthorizationError
from backend.core.logging import get_logger

logger = get_logger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


class StructuredLLMClient:
    """Centralized interface for structured Pydantic-validated LLM generation."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        registry: Optional[ProviderRegistry] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or build_default_registry(self.settings)
        self._sleep = sleep_fn

    def resolve_chain(self, preferred_provider: Optional[str] = None) -> list[str]:
        choice = (preferred_provider or self.settings.llm_provider or "auto").strip().lower()
        if choice != "auto":
            # Enforce opt-in policy immediately if user explicitly requests cloud
            self.registry.get(choice, self.settings)
            return [choice]

        candidates: list[str] = []
        if self.settings.allow_cloud_llm:
            for cloud in ("gemini", "anthropic", "openai"):
                try:
                    prov = self.registry.get(cloud, self.settings)
                    if prov.health_check():
                        candidates.append(cloud)
                except (KeyError, AuthorizationError):
                    continue
        if "ollama" in self.registry.list_available():
            try:
                ollama = self.registry.get("ollama", self.settings)
                if ollama.health_check():
                    candidates.append("ollama")
            except (KeyError, AuthorizationError):
                pass
        return candidates

    def generate_structured(
        self,
        *,
        prompt_builder: Callable[[Optional[str]], str],
        schema_model: Type[ModelT],
        preferred_provider: Optional[str] = None,
        max_retries: Optional[int] = None,
    ) -> tuple[ModelT, str]:
        """Execute structured JSON prompt across resolved providers with validation repair."""
        chain = self.resolve_chain(preferred_provider)
        if not chain:
            raise AIProviderError("No active LLM provider available in registry.")

        retries = self.settings.extraction_max_retries if max_retries is None else max_retries
        errors: list[str] = []

        for prov_name in chain:
            provider: LLMProvider = self.registry.get(prov_name, self.settings)
            feedback: Optional[str] = None
            for attempt in range(max(0, retries) + 1):
                prompt = prompt_builder(feedback)
                try:
                    raw = provider.generate_json(prompt, schema=schema_model.model_json_schema())
                    validated = schema_model.model_validate(raw)
                    return validated, prov_name
                except ValidationError as exc:
                    feedback = str(exc)
                    errors.append(f"{prov_name}#attempt{attempt + 1}: {exc}")
                except AIProviderError as exc:
                    errors.append(f"{prov_name}#attempt{attempt + 1}: {exc}")
                    if attempt < retries:
                        self._sleep(0.3 * (attempt + 1))

        raise AIProviderError(
            f"All LLM providers failed for {schema_model.__name__}: {' | '.join(errors[-2:])}"
        )

