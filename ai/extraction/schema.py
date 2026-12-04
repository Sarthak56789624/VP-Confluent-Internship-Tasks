"""Extensible Pydantic v2 schema for validated, evidence-grounded candidate records."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


PLACEHOLDER_STRINGS = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "not provided",
    "not mentioned",
    "not specified",
}


def _clean_optional_str(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.lower() in PLACEHOLDER_STRINGS:
        return None
    return cleaned


class EvidenceSpan(BaseModel):
    """Source evidence grounding an extracted field back to a resume page and quote."""

    quote: str = ""
    page_number: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertain: bool = False
    uncertainty_reason: Optional[str] = None


class ContactInfo(BaseModel):
    """Candidate identity and contact channels (never invented if absent)."""

    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    links: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @field_validator("full_name", "email", "phone", "location", mode="before")
    @classmethod
    def _strip_placeholders(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_str(value)


class SkillEntry(BaseModel):
    """Technical or domain skill distinguishing claimed vs demonstrated competence."""

    name: str
    category: str = "general"
    competency_type: Literal["demonstrated", "claimed"] = "claimed"
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Skill name cannot be empty")
        return cleaned


class EmploymentEntry(BaseModel):
    """Single employment period with raw/normalized dates and responsibilities."""

    company: Optional[str] = None
    job_title: Optional[str] = None
    start_date_raw: Optional[str] = None
    end_date_raw: Optional[str] = None
    start_ym: Optional[str] = None  # YYYY-MM
    end_ym: Optional[str] = None  # YYYY-MM
    is_current: bool = False
    is_internship: bool = False
    industry: Optional[str] = None
    responsibilities: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    missing_dates: bool = False
    date_uncertain: bool = False
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @field_validator("company", "job_title", "start_date_raw", "end_date_raw", "industry", mode="before")
    @classmethod
    def _clean_fields(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_str(value)


class OverlapPeriod(BaseModel):
    """Represents overlapping employment intervals detected deterministically."""

    start_ym: str
    end_ym: str
    overlap_months: int
    roles: list[str] = Field(default_factory=list)


class EmploymentGap(BaseModel):
    """Represents a gap between consecutive merged full-time employment intervals."""

    start_ym: str
    end_ym: str
    duration_months: int


class ExperienceSummary(BaseModel):
    """Deterministic experience totals, overlaps, gaps, and missing-date flags."""

    total_full_time_months: int = 0
    total_full_time_years: float = 0.0
    total_internship_months: int = 0
    total_internship_years: float = 0.0
    overlapping_periods: list[OverlapPeriod] = Field(default_factory=list)
    employment_gaps: list[EmploymentGap] = Field(default_factory=list)
    roles_with_missing_dates: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[str] = None
    grade: Optional[str] = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class CertificationEntry(BaseModel):
    name: str
    issuer: Optional[str] = None
    year: Optional[str] = None
    credential_id: Optional[str] = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    name: str
    role: Optional[str] = None
    description: Optional[str] = None
    technologies: list[str] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class LeadershipEntry(BaseModel):
    role: Optional[str] = None
    scope: str
    team_size: Optional[int] = Field(default=None, ge=1)
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class CloudDeploymentEntry(BaseModel):
    platform: str  # AWS | Azure | GCP | Kubernetes | Docker | On-Prem | etc.
    services_and_tools: list[str] = Field(default_factory=list)
    description: Optional[str] = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class EvidencedValue(BaseModel):
    value: str
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class UncertainFlag(BaseModel):
    field_path: str
    reason: str
    raw_value: Optional[str] = None
    page_number: Optional[int] = Field(default=None, ge=1)


class ExtractionMetadata(BaseModel):
    provider: str
    model: str = "unknown"
    schema_version: str = "3.0"
    prompt_version: str = "3.0"
    content_hash: str
    cache_hit: bool = False
    attempts: int = 1
    page_count: int = 1
    extracted_at: str


class CandidateProfile(BaseModel):
    """Extensible, validated candidate record extracted from a resume."""

    schema_version: str = "3.0"
    contact: ContactInfo = Field(default_factory=ContactInfo)
    skills: list[SkillEntry] = Field(default_factory=list)
    experience: list[EmploymentEntry] = Field(default_factory=list)
    experience_summary: ExperienceSummary = Field(default_factory=ExperienceSummary)
    education: list[EducationEntry] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    industries: list[EvidencedValue] = Field(default_factory=list)
    tools_and_technologies: list[EvidencedValue] = Field(default_factory=list)
    leadership_experience: list[LeadershipEntry] = Field(default_factory=list)
    cloud_and_deployment: list[CloudDeploymentEntry] = Field(default_factory=list)
    achievements: list[EvidencedValue] = Field(default_factory=list)
    uncertain_items: list[UncertainFlag] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    extensions: dict[str, Any] = Field(default_factory=dict)
    extraction_metadata: Optional[ExtractionMetadata] = None

