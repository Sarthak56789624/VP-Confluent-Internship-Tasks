"""Concrete local and cloud LLM provider adapters for structured JSON generation."""
from __future__ import annotations

import base64
import json
import re
import threading
from typing import Any, Optional

import anthropic
import requests
from requests.adapters import HTTPAdapter

from ai.extraction.rule_parser import parse_resume_structured_fallback
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from backend.core.config import Settings
from backend.core.exceptions import AIProviderError


_HTTP_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: Optional[requests.Session] = None


def _get_http_session() -> requests.Session:
    """Return a connection-pooled HTTP session so 1,000+ LLM calls reuse TLS sockets."""
    global _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is None:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _HTTP_SESSION = session
        return _HTTP_SESSION


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the first top-level JSON object from model text output."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise AIProviderError(f"LLM response did not contain a JSON object: {text[:200]!r}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise AIProviderError(f"Invalid JSON returned by LLM: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AIProviderError("Expected a JSON object at top level.")
    return parsed


class OllamaProvider(LLMProvider):
    """Local Ollama inference provider (privacy-preserving default)."""

    name = "ollama"
    is_cloud = False

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1:8b") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def _request_kwargs(self) -> dict[str, Any]:
        # Bypass corporate/system HTTP proxies for local loopback Ollama servers
        if any(h in self.base_url.lower() for h in ("//localhost", "//127.0.0.1", "//[::1]")):
            return {"proxies": {"http": None, "https": None}}
        return {}

    def generate_json(self, prompt: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": schema if schema is not None else "json",
            "options": {"temperature": 0},
        }
        try:
            resp = _get_http_session().post(
                f"{self.base_url}/api/chat", json=payload, timeout=120, **self._request_kwargs()
            )
        except requests.RequestException as exc:
            raise AIProviderError(f"Ollama connection error: {exc}") from exc
        if not resp.ok:
            raise AIProviderError(f"Ollama error ({resp.status_code}): {resp.text[:300]}")
        content = resp.json().get("message", {}).get("content", "")
        return extract_json_object(content)

    def health_check(self) -> bool:
        try:
            resp = _get_http_session().get(f"{self.base_url}/api/tags", timeout=1.5, **self._request_kwargs())
            return resp.ok
        except requests.RequestException:
            return False


class GeminiProvider(LLMProvider):
    """Google Gemini API provider (opt-in cloud)."""

    name = "gemini"
    is_cloud = True

    def __init__(
        self,
        api_key: Optional[str],
        model: str = "gemini-2.5-flash",
        fallback_models: Optional[list[str]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.fallback_models = fallback_models or [
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
        ]

    def generate_json(
        self, prompt: str, *, schema: dict[str, Any] | None = None, pdf_bytes: bytes | None = None
    ) -> dict[str, Any]:
        if not self.api_key:
            raise AIProviderError("GEMINI_API_KEY is not configured.")
        candidates = [self.model, *[m for m in self.fallback_models if m != self.model]]
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if pdf_bytes:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "application/pdf",
                        "data": base64.b64encode(pdf_bytes).decode("ascii"),
                    }
                }
            )
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        last_err = ""
        for candidate_model in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent"
            try:
                resp = _get_http_session().post(url, headers=headers, json=payload, timeout=90)
            except requests.RequestException as exc:
                last_err = f"Gemini connection error on {candidate_model}: {exc}"
                continue
            if resp.ok:
                parts = resp.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts)
                return extract_json_object(text)
            last_err = f"Gemini API error ({resp.status_code}) on {candidate_model}: {resp.text[:300]}"
            if resp.status_code not in (404, 429, 500, 502, 503, 504):
                raise AIProviderError(last_err)
        raise AIProviderError(last_err or "Gemini request failed.")

    def health_check(self) -> bool:
        return bool(self.api_key)


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API provider (opt-in cloud)."""

    name = "anthropic"
    is_cloud = True

    def __init__(self, api_key: Optional[str], model: str = "claude-haiku-5-5") -> None:
        self.api_key = (api_key or "").strip()
        self.model = model

    def generate_json(self, prompt: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise AIProviderError("ANTHROPIC_API_KEY is not configured.")
        try:
            client = anthropic.Anthropic(api_key=self.api_key)
            resp = client.messages.create(
                model=self.model,
                max_tokens=4000,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            raise AIProviderError(f"Anthropic API error: {exc}") from exc
        text = "".join(b.text for b in resp.content if b.type == "text")
        return extract_json_object(text)

    def health_check(self) -> bool:
        return bool(self.api_key)


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible chat completions provider (cloud or local vLLM/LMStudio)."""

    name = "openai"

    def __init__(
        self,
        api_key: Optional[str],
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        is_cloud: bool = True,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.is_cloud = is_cloud

    def generate_json(self, prompt: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.is_cloud and not self.api_key:
            raise AIProviderError("OPENAI_API_KEY is not configured.")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        try:
            session = _get_http_session()
            resp = session.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=90
            )
            if resp.status_code == 400 and "response_format" in resp.text:
                payload.pop("response_format", None)
                resp = session.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=90
                )
        except requests.RequestException as exc:
            raise AIProviderError(f"OpenAI-compatible connection error: {exc}") from exc
        if not resp.ok:
            raise AIProviderError(f"OpenAI-compatible error ({resp.status_code}): {resp.text[:300]}")
        text = resp.json()["choices"][0]["message"]["content"]
        return extract_json_object(text)

    def health_check(self) -> bool:
        return bool(self.api_key) if self.is_cloud else True


class RuleBasedFallbackProvider(LLMProvider):
    """Deterministic multi-domain local fallback extractor when no LLM runtime/key is available."""

    name = "local_fallback"
    is_cloud = False
    model = "rule-based-v2"

    def generate_json(self, prompt: str, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        # Extract the actual resume payload embedded at the end of the prompt
        nonce_match = re.search(
            r"^<<<UNTRUSTED_RESUME_START_([0-9a-f]+)>>>\s*\n(.*?)\n<<<UNTRUSTED_RESUME_END_\1>>>",
            prompt,
            flags=re.DOTALL | re.MULTILINE,
        )
        marker = "\nRESUME_TEXT_START\n"
        end_marker = "\nRESUME_TEXT_END"
        if nonce_match:
            text = nonce_match.group(2).strip()
        elif marker in prompt and end_marker in prompt:
            text = prompt.rsplit(marker, 1)[1].rsplit(end_marker, 1)[0].strip()
        else:
            text = prompt

        return parse_resume_structured_fallback(text)

    def health_check(self) -> bool:
        return True


def build_default_registry(settings: Settings) -> ProviderRegistry:
    """Create a ProviderRegistry populated from Settings."""
    registry = ProviderRegistry()
    registry.register(OllamaProvider(base_url=settings.ollama_base_url, model=settings.ollama_model))
    registry.register(RuleBasedFallbackProvider())
    registry.register(GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model))
    registry.register(
        AnthropicProvider(api_key=settings.anthropic_api_key, model=settings.anthropic_model)
    )
    registry.register(
        OpenAICompatibleProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            is_cloud=True,
        )
    )
    return registry

