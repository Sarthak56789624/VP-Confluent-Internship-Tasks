"""LangGraph-orchestrated HR reasoning workflow converting NL queries to evidence-backed results."""
from __future__ import annotations

from typing import Optional

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from agent.executor import DeterministicQueryExecutor, ReasoningResponse
from agent.parser import merge_follow_up_spec, parse_hr_query_deterministic
from agent.spec import SearchSpecification
from agent.spelling import SpellingSuggestion, format_spelling_banner, resolve_query_spelling
from agent.state import AgentState, GraphWorkflowState
from ai.embeddings.base import EmbeddingProvider
from ai.llm.client import StructuredLLMClient
from ai.prompts.search_prompts import build_query_understanding_prompt
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AIProviderError, AuthorizationError
from backend.core.logging import get_logger

logger = get_logger(__name__)


def build_agent_placeholder_state(conversation_id: str, query: str) -> AgentState:
    """Preserved Phase 1 helper for lightweight state initialization."""
    return AgentState(conversation_id=conversation_id, query=query)


class ResumeReasoningAgent:
    """LangGraph workflow orchestrator for natural-language candidate reasoning."""

    def __init__(
        self,
        db: Session,
        embedding_provider: EmbeddingProvider,
        *,
        settings: Optional[Settings] = None,
        llm_client: Optional[StructuredLLMClient] = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.executor = DeterministicQueryExecutor(db, embedding_provider)
        self.llm_client = llm_client or StructuredLLMClient(settings=self.settings)
        self._graph = self._compile_graph()

    def _compile_graph(self):
        graph = StateGraph(GraphWorkflowState)
        graph.add_node("understand_query", self._node_understand_query)
        graph.add_node("clarify", self._node_clarify)
        graph.add_node("execute_search", self._node_execute_search)
        graph.add_node("execute_similar", self._node_execute_similar)
        graph.add_node("execute_compare", self._node_execute_compare)

        graph.add_edge(START, "understand_query")
        graph.add_conditional_edges(
            "understand_query",
            self._route_after_understanding,
            {
                "clarify": "clarify",
                "similar": "execute_similar",
                "compare": "execute_compare",
                "search": "execute_search",
            },
        )
        graph.add_edge("clarify", END)
        graph.add_edge("execute_search", END)
        graph.add_edge("execute_similar", END)
        graph.add_edge("execute_compare", END)
        return graph.compile()

    def _node_understand_query(self, state: GraphWorkflowState) -> GraphWorkflowState:
        query = state["query"]
        spell_res = resolve_query_spelling(query, db=self.db)
        effective_query = spell_res.corrected_query

        prior_spec_raw = state.get("prior_spec")
        prior_spec = SearchSpecification.model_validate(prior_spec_raw) if prior_spec_raw else None
        prior_cands = state.get("prior_candidates") or []

        preferred_provider = state.get("provider_used")
        spec: Optional[SearchSpecification] = None
        used_provider = "deterministic_parser"

        try:
            chain = self.llm_client.resolve_chain(preferred_provider)
            if chain:
                spec, used_provider = self.llm_client.generate_structured(
                    prompt_builder=lambda fb: build_query_understanding_prompt(
                        effective_query,
                        prior_spec=prior_spec,
                        prior_candidates=prior_cands,
                        validation_feedback=fb,
                    ),
                    schema_model=SearchSpecification,
                    preferred_provider=preferred_provider,
                )
                if spec.is_follow_up and prior_spec is not None and spec.follow_up_action == "refine":
                    spec = merge_follow_up_spec(prior_spec, spec)
        except AuthorizationError:
            raise
        except AIProviderError as exc:
            logger.info("LLM NLU fallback to deterministic parser (%s)", exc)

        if spec is None:
            spec = parse_hr_query_deterministic(effective_query, prior_spec=prior_spec)

        if spell_res.related_map:
            merged_related = dict(spec.related_terms)
            for k, vals in spell_res.related_map.items():
                merged_related[k] = list(dict.fromkeys([*merged_related.get(k, []), *vals]))
            spec.related_terms = merged_related

        return {
            "specification": spec.model_dump(mode="json"),
            "provider_used": used_provider,
            "needs_clarification": spec.needs_clarification or spec.intent == "clarify",
            "clarification_questions": spec.clarification_questions,
            "corrected_query": effective_query if spell_res.suggestions else None,
            "spelling_suggestions": [s.model_dump(mode="json") for s in spell_res.suggestions],
        }

    def _route_after_understanding(self, state: GraphWorkflowState) -> str:
        spec = SearchSpecification.model_validate(state["specification"])
        if state.get("needs_clarification") or spec.intent == "clarify":
            return "clarify"
        if spec.intent == "similar":
            return "similar"
        if spec.intent == "compare":
            return "compare"
        return "search"

    def _node_clarify(self, state: GraphWorkflowState) -> GraphWorkflowState:
        questions = state.get("clarification_questions") or [
            "Could you specify required skills, experience years, or industry?"
        ]
        return {
            "matches": [],
            "comparison": [],
            "summary_text": "Clarification needed before searching: " + " ".join(questions),
        }

    def _with_spelling_banner(self, state: GraphWorkflowState, text: str) -> str:
        raw_suggs = state.get("spelling_suggestions") or []
        if not raw_suggs:
            return text
        banner = format_spelling_banner([SpellingSuggestion.model_validate(s) for s in raw_suggs])
        return f"{banner}\n\n{text}" if banner else text

    def _node_execute_search(self, state: GraphWorkflowState) -> GraphWorkflowState:
        spec = SearchSpecification.model_validate(state["specification"])
        results = self.executor.execute_search(spec)
        return {
            "matches": [m.model_dump(mode="json") for m in results],
            "comparison": [],
            "summary_text": self._with_spelling_banner(state, f"Found {len(results)} matching candidate(s)."),
        }

    def _node_execute_similar(self, state: GraphWorkflowState) -> GraphWorkflowState:
        spec = SearchSpecification.model_validate(state["specification"])
        target = spec.similar_to or ""
        if not target and state.get("prior_candidates"):
            target = state["prior_candidates"][0].get("candidate_id", "")
        results, err_msg = self.executor.execute_similar(target)
        if err_msg:
            return {
                "needs_clarification": True,
                "clarification_questions": [err_msg],
                "matches": [],
                "comparison": [],
                "summary_text": err_msg,
            }
        return {
            "matches": [m.model_dump(mode="json") for m in results],
            "comparison": [],
            "summary_text": f"Found {len(results)} similar candidate(s).",
        }

    def _node_execute_compare(self, state: GraphWorkflowState) -> GraphWorkflowState:
        spec = SearchSpecification.model_validate(state["specification"])
        ids = list(spec.compare_targets)
        if not ids and state.get("prior_candidates"):
            ids = [c["candidate_id"] for c in state["prior_candidates"][:5] if "candidate_id" in c]
        if not ids:
            msg = "Please specify or first search candidates to compare."
            return {
                "needs_clarification": True,
                "clarification_questions": [msg],
                "matches": [],
                "comparison": [],
                "summary_text": msg,
            }
        comp = self.executor.execute_compare(ids)
        return {
            "matches": [],
            "comparison": comp,
            "summary_text": f"Prepared side-by-side comparison for {len(comp)} candidate(s).",
        }

    def run(
        self,
        *,
        conversation_id: str,
        query: str,
        prior_spec: Optional[SearchSpecification] = None,
        prior_candidates: Optional[list[dict]] = None,
        provider_name: Optional[str] = None,
    ) -> ReasoningResponse:
        """Execute the LangGraph HR reasoning pipeline."""
        initial: GraphWorkflowState = {
            "conversation_id": conversation_id,
            "query": query,
            "prior_spec": prior_spec.model_dump(mode="json") if prior_spec else None,
            "prior_candidates": prior_candidates or [],
        }
        if provider_name:
            initial["provider_used"] = provider_name

        final_state = self._graph.invoke(initial)
        spec = SearchSpecification.model_validate(final_state["specification"])
        return ReasoningResponse(
            conversation_id=conversation_id,
            intent=spec.intent,
            specification=spec,
            needs_clarification=bool(final_state.get("needs_clarification", False)),
            clarification_questions=list(final_state.get("clarification_questions", [])),
            corrected_query=final_state.get("corrected_query"),
            spelling_suggestions=list(final_state.get("spelling_suggestions", [])),
            matches=final_state.get("matches", []),
            comparison=final_state.get("comparison", []),
            provider_used=final_state.get("provider_used", "deterministic_parser"),
            summary_text=final_state.get("summary_text", ""),
        )
