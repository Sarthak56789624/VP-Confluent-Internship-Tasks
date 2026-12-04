"""Evidence-based candidate ranking, score breakdown, and human-review models."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

PROTECTED_CHARACTERISTICS = {
    "age",
    "dob",
    "date_of_birth",
    "gender",
    "sex",
    "race",
    "ethnicity",
    "religion",
    "nationality",
    "marital_status",
    "disability",
    "sexual_orientation",
    "passport_number",
}

SCORE_DISCLAIMER = (
    "Evidence-based criteria alignment index for HR review only; "
    "not a hiring probability or automated hiring decision."
)


class RankingWeights(BaseModel):
    """HR-configurable criteria weights (never includes protected characteristics)."""

    skills: float = Field(default=0.30, ge=0.0, le=100.0)
    experience: float = Field(default=0.25, ge=0.0, le=100.0)
    projects: float = Field(default=0.15, ge=0.0, le=100.0)
    domain: float = Field(default=0.10, ge=0.0, le=100.0)
    certifications: float = Field(default=0.10, ge=0.0, le=100.0)
    semantic_similarity: float = Field(default=0.10, ge=0.0, le=100.0)
    demonstrated_skill_multiplier: float = Field(default=1.0, ge=0.1, le=2.0)
    claimed_skill_multiplier: float = Field(default=0.45, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_non_zero_total(self) -> "RankingWeights":
        total = (
            self.skills
            + self.experience
            + self.projects
            + self.domain
            + self.certifications
            + self.semantic_similarity
        )
        if total <= 0:
            raise ValueError("At least one ranking criterion weight must be > 0.")
        if self.claimed_skill_multiplier > self.demonstrated_skill_multiplier:
            raise ValueError("claimed_skill_multiplier cannot exceed demonstrated_skill_multiplier.")
        return self

    def normalized(self) -> dict[str, float]:
        total = (
            self.skills
            + self.experience
            + self.projects
            + self.domain
            + self.certifications
            + self.semantic_similarity
        )
        return {
            "skills": self.skills / total,
            "experience": self.experience / total,
            "projects": self.projects / total,
            "domain": self.domain / total,
            "certifications": self.certifications / total,
            "semantic_similarity": self.semantic_similarity / total,
        }


class ScoreComponent(BaseModel):
    """Single transparent criterion contribution in a candidate's score breakdown."""

    criterion: str
    weight_applied: float
    raw_score: float  # 0.0 to 1.0
    weighted_points: float  # contribution toward 0..100 relevance_index
    reason: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class CandidateFeatureVector(BaseModel):
    """Non-protected structured signals fed into modular rankers / future LTR models."""

    candidate_id: str
    full_name: Optional[str] = None
    mandatory_met: bool
    failed_mandatory_reasons: list[str] = Field(default_factory=list)
    skills_score: float = Field(default=0.0, ge=0.0, le=1.0)
    experience_score: float = Field(default=0.0, ge=0.0, le=1.0)
    projects_score: float = Field(default=0.0, ge=0.0, le=1.0)
    domain_score: float = Field(default=0.0, ge=0.0, le=1.0)
    certifications_score: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    total_full_time_years: float = 0.0
    demonstrated_skills_matched: list[str] = Field(default_factory=list)
    claimed_skills_matched: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    uncertain_items: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    component_reasons: dict[str, str] = Field(default_factory=dict)

    def to_numeric_features(self) -> list[float]:
        """Fixed-order numeric feature vector suitable for supervised Learning-to-Rank models."""
        return [
            1.0 if self.mandatory_met else 0.0,
            self.skills_score,
            self.experience_score,
            self.projects_score,
            self.domain_score,
            self.certifications_score,
            self.semantic_score,
            float(len(self.demonstrated_skills_matched)),
            float(len(self.claimed_skills_matched)),
        ]


class RankedCandidate(BaseModel):
    """Ranked candidate result with breakdown, missing/uncertain info, and review status."""

    rank: int
    candidate_id: str
    full_name: Optional[str] = None
    mandatory_met: bool
    failed_mandatory_reasons: list[str] = Field(default_factory=list)
    review_bucket: Literal["recommended_for_review", "needs_human_clarification"]
    relevance_index: float  # 0.0 - 100.0 (not a hiring probability)
    score_disclaimer: str = SCORE_DISCLAIMER
    total_full_time_years: float = 0.0
    demonstrated_skills_matched: list[str] = Field(default_factory=list)
    claimed_skills_matched: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    uncertain_items: list[str] = Field(default_factory=list)
    score_breakdown: list[ScoreComponent] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    explanation: str = ""
    human_review_status: str = "pending_review"


class CandidateComparisonResult(BaseModel):
    """Candidate-to-candidate comparison matrix across ranking criteria."""

    candidates: list[RankedCandidate] = Field(default_factory=list)
    leaders_by_criterion: dict[str, Optional[str]] = Field(default_factory=dict)
    summary: str = ""


class RankingResponse(BaseModel):
    query: str
    weights_used: RankingWeights
    score_disclaimer: str = SCORE_DISCLAIMER
    recommended_for_review: list[RankedCandidate] = Field(default_factory=list)
    needs_human_clarification: list[RankedCandidate] = Field(default_factory=list)
    comparison: Optional[CandidateComparisonResult] = None

