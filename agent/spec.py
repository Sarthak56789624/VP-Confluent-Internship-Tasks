"""Validated structured search specifications for natural-language HR reasoning."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class BooleanNode(BaseModel):
    """Safe recursive boolean AST (AND / OR / NOT / TERM) — never compiled to raw SQL."""

    op: Literal["AND", "OR", "NOT", "TERM"]
    term: Optional[str] = None
    children: list["BooleanNode"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_structure(self) -> "BooleanNode":
        if self.op == "TERM":
            if not self.term or not self.term.strip():
                raise ValueError("TERM node must specify a non-empty term.")
            self.term = self.term.strip()
        elif self.op == "NOT":
            if len(self.children) != 1 and not (self.term and self.term.strip()):
                raise ValueError("NOT node must wrap exactly 1 child or a term.")
            if not self.children and self.term:
                self.children = [BooleanNode(op="TERM", term=self.term.strip())]
                self.term = None
        else:
            if len(self.children) < 1:
                raise ValueError(f"{self.op} node requires at least 1 child.")
        return self


BooleanNode.model_rebuild()


def validate_boolean_depth(node: Optional[BooleanNode], depth: int = 1, max_depth: int = 6) -> None:
    if node is None:
        return
    if depth > max_depth:
        raise ValueError(f"Boolean expression exceeds max nesting depth ({max_depth}).")
    for child in node.children:
        validate_boolean_depth(child, depth + 1, max_depth=max_depth)


class ExperienceRange(BaseModel):
    """Deterministic or approximate years-of-experience requirement."""

    min_years: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    max_years: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    approximate_target: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    approximate_tolerance: float = Field(default=1.5, ge=0.25, le=5.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ExperienceRange":
        if (
            self.min_years is not None
            and self.max_years is not None
            and self.max_years < self.min_years
        ):
            raise ValueError("max_years cannot be less than min_years.")
        if self.approximate_target is not None:
            if self.min_years is None:
                self.min_years = max(0.0, round(self.approximate_target - self.approximate_tolerance, 2))
            if self.max_years is None:
                self.max_years = round(self.approximate_target + self.approximate_tolerance, 2)
        return self


class MandatoryCriteria(BaseModel):
    skills: list[str] = Field(default_factory=list)
    boolean_expr: Optional[BooleanNode] = None
    industries: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    experience_range: Optional[ExperienceRange] = None
    require_leadership: bool = False
    require_cloud_deployment: bool = False
    require_strong_ai_ml_projects: bool = False
    semantic_topics: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_depth(self) -> "MandatoryCriteria":
        validate_boolean_depth(self.boolean_expr)
        return self


class PreferredCriteria(BaseModel):
    skills: list[str] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    semantic_topics: list[str] = Field(default_factory=list)


class ExcludedCriteria(BaseModel):
    skills: list[str] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    exclude_internships: bool = False


class SearchSpecification(BaseModel):
    """Validated structured representation of a natural-language HR instruction."""

    intent: Literal["search", "compare", "similar", "clarify", "explain"] = "search"
    is_follow_up: bool = False
    follow_up_action: Literal["replace", "refine", "compare", "similar_to_result", "explain"] = "replace"
    mandatory: MandatoryCriteria = Field(default_factory=MandatoryCriteria)
    preferred: PreferredCriteria = Field(default_factory=PreferredCriteria)
    optional: list[str] = Field(default_factory=list)
    excluded: ExcludedCriteria = Field(default_factory=ExcludedCriteria)
    missing_preferred_only: bool = False
    similar_to: Optional[str] = None
    compare_targets: list[str] = Field(default_factory=list)
    semantic_query: str = ""
    related_terms: dict[str, list[str]] = Field(default_factory=dict)
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    ambiguity_reasons: list[str] = Field(default_factory=list)

