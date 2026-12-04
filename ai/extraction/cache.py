"""Persistent extraction cache keyed by content hash, schema version, and provider."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from ai.extraction.schema import CandidateProfile
from backend.core.logging import get_logger

logger = get_logger(__name__)


def compute_content_hash(pages: list[str]) -> str:
    """Compute deterministic SHA-256 hash over normalized page texts."""
    joined = "\n<<PAGE_BREAK>>\n".join(pages)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


class ExtractionCache:
    """Disk-backed JSON cache storing validated CandidateProfile records per content hash."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(
        self,
        content_hash: str,
        *,
        schema_version: str,
        prompt_version: str,
        provider_scope: str,
    ) -> Path:
        safe_scope = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in provider_scope)
        key = f"{content_hash}_{schema_version}_{prompt_version}_{safe_scope}"
        return self.cache_dir / f"{key}.json"

    def get(
        self,
        content_hash: str,
        *,
        schema_version: str,
        prompt_version: str,
        provider_scope: str,
    ) -> Optional[CandidateProfile]:
        path = self._entry_path(
            content_hash,
            schema_version=schema_version,
            prompt_version=prompt_version,
            provider_scope=provider_scope,
        )
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            profile = CandidateProfile.model_validate(raw)
            if profile.extraction_metadata is not None:
                profile.extraction_metadata.cache_hit = True
            return profile
        except Exception as exc:
            logger.warning("Ignoring invalid extraction cache entry %s: %s", path.name, exc)
            return None

    def put(
        self,
        profile: CandidateProfile,
        *,
        content_hash: str,
        schema_version: str,
        prompt_version: str,
        provider_scope: str,
    ) -> Path:
        path = self._entry_path(
            content_hash,
            schema_version=schema_version,
            prompt_version=prompt_version,
            provider_scope=provider_scope,
        )
        path.write_text(
            json.dumps(profile.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

