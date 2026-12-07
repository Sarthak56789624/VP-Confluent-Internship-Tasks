"""Typed state models for multi-turn candidate search, reasoning, and comparison."""
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agent.spec import SearchSpecification


class SearchConstraints(BaseModel):
    """Phase 1 compatibility constraint model."""

    mandatory: list[str] = Field(default_factory=list)
    preferred: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)
    approximate: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)
    min_years_experience: Optional[float] = None
    max_years_experience: Optional[float] = None


class AgentState(BaseModel):
    """High-level conversational search state."""

    conversation_id: str
    query: str
    intent: Literal["search", "compare", "similar", "clarify", "explain"] = "search"
    constraints: SearchConstraints = Field(default_factory=SearchConstraints)
    specification: SearchSpecification = Field(default_factory=SearchSpecification)
    candidate_ids: list[str] = Field(default_factory=list)
    missing_info_flags: list[str] = Field(default_factory=list)
    response_text: str = ""


class GraphWorkflowState(TypedDict, total=False):
    """LangGraph StateGraph dictionary payload."""

    conversation_id: str
    query: str
    prior_spec: Optional[dict[str, Any]]
    prior_candidates: list[dict[str, Any]]
    specification: dict[str, Any]
    provider_used: str
    needs_clarification: bool
    clarification_questions: list[str]
    corrected_query: Optional[str]
    spelling_suggestions: list[dict[str, Any]]
    matches: list[dict[str, Any]]
    comparison: list[dict[str, Any]]
    summary_text: str
