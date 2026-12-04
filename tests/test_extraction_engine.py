"""Tests for extraction experience math, retries, fallbacks, caching, privacy, and API."""
from datetime import date

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from ai.extraction.cache import ExtractionCache
from ai.extraction.experience import compute_experience_summary
from ai.extraction.extractor import ResumeExtractor
from ai.extraction.schema import CandidateProfile, EmploymentEntry
from ai.providers.base import LLMProvider
from ai.providers.registry import ProviderRegistry
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AIProviderError, AuthorizationError
from backend.main import create_app


def test_experience_engine_separates_gaps_overlaps_and_missing_dates():
    entries = [
        EmploymentEntry(company="A", job_title="Dev", start_date_raw="2018-01", end_date_raw="2019-01"),
        EmploymentEntry(company="B", job_title="Dev", start_date_raw="2019-07", end_date_raw="2021-01"),
        EmploymentEntry(company="C", job_title="Lead", start_date_raw="2020-07", end_date_raw="2022-01"),
        EmploymentEntry(company="D", job_title="Advisor", start_date_raw=None, end_date_raw=None),
    ]
    summary = compute_experience_summary(entries, reference_date=date(2026, 12, 4))

    # A = 12m; B+C merged = 2019-07..2022-01 = 30m -> total = 42m (3.5 yrs)
    assert summary.total_full_time_months == 42
    assert summary.total_full_time_years == 3.5
    assert len(summary.overlapping_periods) == 1
    assert summary.overlapping_periods[0].overlap_months == 6
    assert len(summary.employment_gaps) == 1
    assert summary.employment_gaps[0].duration_months == 6
    assert summary.employment_gaps[0].start_ym == "2019-01"
    assert summary.employment_gaps[0].end_ym == "2019-07"
    assert summary.roles_with_missing_dates == ["Advisor @ D"]


class _FlakyValidationProvider(LLMProvider):
    name = "flaky"
    is_cloud = False

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, prompt: str, *, schema=None):
        self.calls += 1
        if self.calls == 1:
            return {"skills": [{"name": ""}]}  # Triggers Pydantic ValidationError
        return {
            "contact": {"full_name": "Jane Doe", "evidence": [{"quote": "Jane Doe", "page_number": 2}]},
            "skills": [],
            "experience": [],
        }

    def health_check(self) -> bool:
        return True


class _AlwaysFailProvider(LLMProvider):
    name = "primary_fail"
    is_cloud = False

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, prompt: str, *, schema=None):
        self.calls += 1
        raise AIProviderError("Temporary 503 overload")

    def health_check(self) -> bool:
        return False


def test_extractor_retries_validation_error_and_grounds_page_numbers(tmp_path):
    settings = Settings(_env_file=None, extraction_cache_dir=tmp_path / "cache", extraction_max_retries=2)
    reg = ProviderRegistry()
    flaky = _FlakyValidationProvider()
    reg.register(flaky)

    extractor = ResumeExtractor(
        settings=settings,
        registry=reg,
        cache=ExtractionCache(tmp_path / "cache"),
        retry_sleep_fn=lambda _s: None,
    )
    profile = extractor.extract(pages=["Jane Doe\njane@example.com"], provider_name="flaky")

    assert flaky.calls == 2
    assert profile.contact.full_name == "Jane Doe"
    # Evidence grounder corrects wrong page_number (2 -> 1)
    assert profile.contact.evidence[0].page_number == 1
    assert profile.extraction_metadata is not None
    assert profile.extraction_metadata.attempts == 2


def test_extractor_falls_back_after_retries_and_uses_cache(tmp_path):
    settings = Settings(
        _env_file=None,
        extraction_cache_dir=tmp_path / "cache",
        extraction_max_retries=1,
        llm_provider="primary_fail",
    )
    reg = ProviderRegistry()
    failing = _AlwaysFailProvider()
    backup = _FlakyValidationProvider()
    backup.calls = 1  # Succeeds immediately on next call
    reg.register(failing)
    reg.register(backup)
    # Register fallback under local_fallback slot so chain ['primary_fail', 'local_fallback'] runs
    backup.name = "local_fallback"
    reg.register(backup)

    cache = ExtractionCache(tmp_path / "cache")
    extractor = ResumeExtractor(settings=settings, registry=reg, cache=cache, retry_sleep_fn=lambda _s: None)

    first = extractor.extract(pages=["Jane Doe\nPython developer"])
    assert failing.calls == 2  # initial + 1 retry
    assert first.extraction_metadata is not None
    assert first.extraction_metadata.cache_hit is False
    assert first.extraction_metadata.provider == "local_fallback"

    # Second call with identical text hits cache without calling providers again
    calls_before = failing.calls
    second = extractor.extract(pages=["Jane Doe\nPython developer"])
    assert failing.calls == calls_before
    assert second.extraction_metadata is not None
    assert second.extraction_metadata.cache_hit is True


def test_extractor_blocks_explicit_cloud_provider_when_opt_in_disabled(tmp_path):
    settings = Settings(_env_file=None, allow_cloud_llm=False, extraction_cache_dir=tmp_path / "cache")
    extractor = ResumeExtractor(settings=settings, cache=ExtractionCache(tmp_path / "cache"))
    with pytest.raises(AuthorizationError):
        extractor.extract(text="Jane Doe", provider_name="gemini")


def test_extensible_candidate_schema_preserves_custom_extensions():
    profile = CandidateProfile(extensions={"security_clearance": "Secret", "notice_period_days": 30})
    assert profile.extensions["security_clearance"] == "Secret"


def test_extraction_api_persists_and_lists_candidates(tmp_path, monkeypatch):
    db_path = tmp_path / "extract_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESUME_STORAGE_DIR", str(tmp_path / "data" / "resumes"))
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()

    command.upgrade(Config("alembic.ini"), "head")
    app = create_app()

    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/setup-admin",
            json={"email": "admin@test.local", "full_name": "Admin", "password": "secret123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        resp = client.post(
            "/api/v1/extract",
            headers=headers,
            json={
                "pages": ["Anita Rao\nanita@example.com\nhttps://github.com/anitarao"],
                "provider": "local_fallback",
                "persist": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        cid = body["candidate_id"]
        assert cid is not None
        assert body["profile"]["contact"]["full_name"] == "Anita Rao"
        assert body["profile"]["contact"]["email"] == "anita@example.com"

        list_resp = client.get("/api/v1/candidates", headers=headers)
        assert list_resp.status_code == 200
        assert len(list_resp.json()["items"]) == 1

        detail_resp = client.get(f"/api/v1/candidates/{cid}", headers=headers)
        assert detail_resp.status_code == 200
        assert detail_resp.json()["profile"]["contact"]["full_name"] == "Anita Rao"

    get_settings.cache_clear()

