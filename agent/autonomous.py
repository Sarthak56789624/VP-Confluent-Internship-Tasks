"""Autonomous multi-step LangGraph recruitment agent coordinating tools with guardrails."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from typing_extensions import TypedDict

from agent.parser import merge_follow_up_spec, parse_hr_query_deterministic
from agent.spec import SearchSpecification
from agent.spelling import SpellingSuggestion, format_spelling_banner, resolve_query_spelling
from agent.tools import SENSITIVE_TOOLS, RecruitmentToolkit, ToolRunner
from ai.embeddings.base import EmbeddingProvider
from ai.extraction.schema import CandidateProfile
from ai.llm.client import StructuredLLMClient
from ai.prompts.search_prompts import build_query_understanding_prompt
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AIProviderError, AuthorizationError
from backend.core.logging import get_logger
from database.models import AuditLog, CandidateProfileRecord

logger = get_logger(__name__)


class AutonomousWorkflowState(TypedDict, total=False):
    conversation_id: str
    query: str
    prior_spec: Optional[dict[str, Any]]
    prior_candidates: list[dict[str, Any]]
    pending_confirmation: Optional[dict[str, Any]]
    confirmed: bool
    provider_used: str
    specification: dict[str, Any]
    wants_report: bool
    report_target_name: Optional[str]
    plan: list[dict[str, Any]]
    step_index: int
    max_steps: int
    started_at: float
    execution_timeout_seconds: float
    visited_signatures: list[str]
    working_candidate_ids: list[str]
    matches: list[dict[str, Any]]
    evidence_by_candidate: dict[str, list[dict[str, Any]]]
    experience_by_candidate: dict[str, dict[str, Any]]
    comparison: list[dict[str, Any]]
    reports: list[dict[str, Any]]
    tool_history: list[dict[str, Any]]
    audit_events: list[dict[str, Any]]
    errors: list[str]
    awaiting_confirmation: bool
    needs_clarification: bool
    clarification_questions: list[str]
    corrected_query: Optional[str]
    spelling_suggestions: list[dict[str, Any]]
    loop_stopped_reason: Optional[str]
    summary_text: str


class AutonomousAgentResponse(BaseModel):
    conversation_id: str
    status: str  # completed | needs_clarification | awaiting_confirmation | partial | failed
    intent: str
    specification: SearchSpecification
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    corrected_query: Optional[str] = None
    spelling_suggestions: list[dict[str, Any]] = Field(default_factory=list)
    awaiting_confirmation: bool = False
    pending_confirmation: Optional[dict[str, Any]] = None
    matches: list[dict[str, Any]] = Field(default_factory=list)
    comparison: list[dict[str, Any]] = Field(default_factory=list)
    reports: list[dict[str, Any]] = Field(default_factory=list)
    evidence_by_candidate: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    experience_by_candidate: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    loop_stopped_reason: Optional[str] = None
    provider_used: str = "deterministic_parser"
    summary_text: str = ""


class AutonomousRecruitmentAgent:
    """Multi-step LangGraph recruitment agent with tool planning, loop guards, and confirmation."""

    def __init__(
        self,
        db: Session,
        embedding_provider: EmbeddingProvider,
        *,
        settings: Optional[Settings] = None,
        llm_client: Optional[StructuredLLMClient] = None,
        toolkit: Optional[RecruitmentToolkit] = None,
        tool_runner: Optional[ToolRunner] = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.llm_client = llm_client or StructuredLLMClient(settings=self.settings)
        self.toolkit = toolkit or RecruitmentToolkit(db, embedding_provider)
        self.tool_runner = tool_runner or ToolRunner(
            self.toolkit, timeout_seconds=self.settings.agent_tool_timeout_seconds
        )
        self._graph = self._compile_graph()

    def _compile_graph(self):
        graph = StateGraph(AutonomousWorkflowState)
        graph.add_node("understand_query", self._node_understand_query)
        graph.add_node("plan_tools", self._node_plan_tools)
        graph.add_node("execute_tool_step", self._node_execute_tool_step)
        graph.add_node("synthesize", self._node_synthesize)

        graph.add_edge(START, "understand_query")
        graph.add_conditional_edges(
            "understand_query",
            self._route_after_understand,
            {"synthesize": "synthesize", "plan_tools": "plan_tools"},
        )
        graph.add_edge("plan_tools", "execute_tool_step")
        graph.add_conditional_edges(
            "execute_tool_step",
            self._route_after_tool_step,
            {"continue": "execute_tool_step", "synthesize": "synthesize"},
        )
        graph.add_edge("synthesize", END)
        return graph.compile()

    def _node_understand_query(self, state: AutonomousWorkflowState) -> AutonomousWorkflowState:
        query = state["query"].strip()
        spell_res = resolve_query_spelling(query, db=self.db)
        effective_query = spell_res.corrected_query
        q_lower = effective_query.lower()
        prior_spec_raw = state.get("prior_spec")
        prior_spec = SearchSpecification.model_validate(prior_spec_raw) if prior_spec_raw else None
        prior_cands = state.get("prior_candidates") or []

        # Handle explicit confirmation of a pending sensitive action
        pending = state.get("pending_confirmation")
        is_confirm_phrase = bool(re.match(r"^(?:confirm|approve|yes|proceed|go\s+ahead)\b", q_lower))
        if pending and (state.get("confirmed") or is_confirm_phrase):
            spec = prior_spec or SearchSpecification(intent="explain", semantic_query=effective_query)
            return {
                "confirmed": True,
                "specification": spec.model_dump(mode="json"),
                "wants_report": True,
                "provider_used": state.get("provider_used", "deterministic_parser"),
                "needs_clarification": False,
            }

        wants_report = bool(re.search(r"\b(?:generate|create|export|prepare)\b.*\breport\b", q_lower))
        report_target_name: Optional[str] = None
        if wants_report:
            m_name = re.search(r"\breport\s+for\s+([A-Za-z0-9 ._-]+)", effective_query, re.I)
            if m_name:
                report_target_name = m_name.group(1).strip().rstrip(".")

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
            logger.info("LLM understanding fell back to deterministic parser: %s", exc)

        if spec is None:
            # If user solely asks for a report on a prior candidate, avoid triggering ambiguity clarification
            if wants_report and (prior_spec is not None or prior_cands or report_target_name):
                spec = prior_spec or SearchSpecification(intent="explain", semantic_query=effective_query)
            else:
                spec = parse_hr_query_deterministic(effective_query, prior_spec=prior_spec)

        if spell_res.related_map:
            merged_related = dict(spec.related_terms)
            for k, vals in spell_res.related_map.items():
                merged_related[k] = list(dict.fromkeys([*merged_related.get(k, []), *vals]))
            spec.related_terms = merged_related

        return {
            "specification": spec.model_dump(mode="json"),
            "wants_report": wants_report,
            "report_target_name": report_target_name,
            "provider_used": used_provider,
            "needs_clarification": spec.needs_clarification or spec.intent == "clarify",
            "clarification_questions": spec.clarification_questions,
            "corrected_query": effective_query if spell_res.suggestions else None,
            "spelling_suggestions": [s.model_dump(mode="json") for s in spell_res.suggestions],
        }

    def _route_after_understand(self, state: AutonomousWorkflowState) -> str:
        if state.get("needs_clarification"):
            return "synthesize"
        return "plan_tools"

    def _node_plan_tools(self, state: AutonomousWorkflowState) -> AutonomousWorkflowState:
        # Resume pending sensitive action if human just confirmed
        pending = state.get("pending_confirmation")
        if pending and state.get("confirmed"):
            return {
                "plan": [{"tool": pending["tool"], "args": pending["args"]}],
                "step_index": 0,
                "pending_confirmation": None,
                "awaiting_confirmation": False,
                "audit_events": [
                    {
                        "event": "confirmation_approved",
                        "tool": pending["tool"],
                        "action_id": pending.get("action_id"),
                    }
                ],
            }

        spec = SearchSpecification.model_validate(state["specification"])
        plan: list[dict[str, Any]] = []
        prior_cands = state.get("prior_candidates") or []
        prior_ids = [c["candidate_id"] for c in prior_cands if "candidate_id" in c]

        if spec.intent == "similar":
            target = spec.similar_to or (prior_ids[0] if prior_ids else "")
            plan.append({"tool": "_execute_similar", "args": {"target": target}})
            plan.append({"tool": "_enrich_evidence_and_experience", "args": {"topic": target}})
            return {"plan": plan, "step_index": 0}

        if spec.intent == "compare":
            target_ids = list(spec.compare_targets) or prior_ids[:5]
            plan.append({"tool": "compare_candidates", "args": {"candidate_ids": target_ids}})
            return {"plan": plan, "step_index": 0}

        if state.get("wants_report") and (state.get("report_target_name") or prior_ids) and not (
            spec.mandatory.skills or spec.mandatory.industries or spec.mandatory.experience_range
        ):
            target_id = prior_ids[0] if prior_ids else ""
            if state.get("report_target_name"):
                row = self.toolkit.executor._resolve_candidate_by_ref(state["report_target_name"])
                if row is not None:
                    target_id = row.id
            if target_id:
                plan.append(
                    {
                        "tool": "generate_candidate_report",
                        "args": {"candidate_id": target_id, "requirement": state["query"]},
                    }
                )
            return {"plan": plan, "step_index": 0}

        # Multi-step tool workflow for complex requirements
        use_specialized_steps = (
            spec.mandatory.boolean_expr is None
            and not spec.missing_preferred_only
            and not spec.excluded.skills
            and not spec.excluded.keywords
            and not spec.mandatory.require_leadership
            and not spec.mandatory.require_cloud_deployment
            and any(
                [
                    spec.mandatory.skills,
                    spec.mandatory.experience_range is not None,
                    spec.mandatory.industries,
                    spec.mandatory.require_strong_ai_ml_projects,
                ]
            )
        )

        if use_specialized_steps:
            if spec.mandatory.skills:
                skill_args: dict[str, Any] = {"skills": spec.mandatory.skills}
                if spec.related_terms:
                    skill_args["related_terms"] = spec.related_terms
                plan.append({"tool": "search_skills", "args": skill_args})
            if spec.mandatory.experience_range is not None:
                rng = spec.mandatory.experience_range
                plan.append(
                    {
                        "tool": "filter_by_experience",
                        "args": {
                            "min_years": rng.min_years,
                            "max_years": rng.max_years,
                            "exclude_internships": spec.excluded.exclude_internships,
                        },
                    }
                )
            if spec.mandatory.industries:
                ind_args: dict[str, Any] = {"industries": spec.mandatory.industries}
                if spec.related_terms:
                    ind_args["related_terms"] = spec.related_terms
                plan.append({"tool": "search_industry", "args": ind_args})
            if spec.mandatory.require_strong_ai_ml_projects:
                plan.append(
                    {
                        "tool": "search_projects",
                        "args": {"query": spec.semantic_query, "require_ai_ml": True},
                    }
                )
        else:
            # Complex boolean / exclusion / leadership / cloud / missing-preferred uses safe query executor
            plan.append({"tool": "_execute_spec", "args": {"spec": spec.model_dump(mode="json")}})

        # Enrichment steps: deterministic experience calculation + resume evidence (+ optional compare/report)
        plan.append({"tool": "_enrich_evidence_and_experience", "args": {"topic": spec.semantic_query}})
        if re.search(r"\bcompare\b", state["query"], re.I):
            plan.append({"tool": "compare_candidates", "args": {}})
        if state.get("wants_report"):
            plan.append({"tool": "generate_candidate_report", "args": {"requirement": state["query"]}})

        return {"plan": plan, "step_index": 0}

    def _node_execute_tool_step(self, state: AutonomousWorkflowState) -> AutonomousWorkflowState:
        plan = state.get("plan") or []
        idx = state.get("step_index", 0)
        max_steps = state.get("max_steps", self.settings.agent_max_steps)
        started_at = state.get("started_at", time.monotonic())
        exec_timeout = state.get("execution_timeout_seconds", self.settings.agent_execution_timeout_seconds)

        history = list(state.get("tool_history") or [])
        audits = list(state.get("audit_events") or [])
        errors = list(state.get("errors") or [])
        visited = list(state.get("visited_signatures") or [])
        working_ids = state.get("working_candidate_ids")
        matches = list(state.get("matches") or [])
        evidence_map = dict(state.get("evidence_by_candidate") or {})
        exp_map = dict(state.get("experience_by_candidate") or {})
        comparison = list(state.get("comparison") or [])
        reports = list(state.get("reports") or [])

        # Loop / timeout guards
        if idx >= max_steps:
            reason = f"Stopped after reaching max_steps={max_steps}."
            audits.append({"event": "loop_limit_reached", "reason": reason})
            return {"loop_stopped_reason": reason, "audit_events": audits, "step_index": len(plan)}

        if (time.monotonic() - started_at) > exec_timeout:
            reason = f"Execution exceeded timeout ({exec_timeout}s)."
            errors.append(reason)
            audits.append({"event": "execution_timeout", "reason": reason})
            return {"loop_stopped_reason": reason, "errors": errors, "audit_events": audits, "step_index": len(plan)}

        if idx >= len(plan):
            return {"step_index": idx}

        step = plan[idx]
        tool_name = step["tool"]
        args = dict(step.get("args") or {})

        # Inject narrowed working_candidate_ids into downstream filtering/compare/report tools
        if tool_name in ("search_skills", "filter_by_experience", "search_industry", "search_projects"):
            if working_ids is not None:
                args["candidate_ids"] = list(working_ids)
        elif tool_name == "compare_candidates" and not args.get("candidate_ids"):
            args["candidate_ids"] = list(working_ids or [])[:5]
        elif tool_name == "generate_candidate_report" and not args.get("candidate_id"):
            if working_ids:
                args["candidate_id"] = working_ids[0]

        sig = f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"
        if sig in visited:
            reason = f"Prevented duplicate tool loop on {tool_name}."
            audits.append({"event": "duplicate_step_prevented", "tool": tool_name})
            return {"loop_stopped_reason": reason, "audit_events": audits, "step_index": len(plan)}
        visited.append(sig)

        # Human confirmation gate before sensitive actions
        if (
            tool_name in SENSITIVE_TOOLS
            and self.settings.agent_require_confirmation_for_reports
            and not state.get("confirmed", False)
        ):
            if not args.get("candidate_id"):
                return {"step_index": idx + 1, "visited_signatures": visited}
            action_id = str(uuid4())
            pending = {
                "action_id": action_id,
                "tool": tool_name,
                "args": args,
                "reason": f"Human confirmation required before executing sensitive action '{tool_name}'.",
            }
            history.append({"tool": tool_name, "status": "awaiting_confirmation", "args": args})
            audits.append({"event": "confirmation_requested", "tool": tool_name, "action_id": action_id})
            return {
                "awaiting_confirmation": True,
                "pending_confirmation": pending,
                "tool_history": history,
                "audit_events": audits,
                "visited_signatures": visited,
                "step_index": len(plan),
            }

        # Internal multi-candidate enrichment / complex spec helpers
        if tool_name == "_execute_similar":
            res, err_msg = self.toolkit.executor.execute_similar(args["target"])
            if err_msg:
                errors.append(err_msg)
                history.append({"tool": "search_candidates", "status": "error", "error": err_msg})
                audits.append({"event": "tool_executed", "tool": "search_candidates", "status": "error", "error": err_msg})
                return {
                    "errors": errors,
                    "tool_history": history,
                    "audit_events": audits,
                    "visited_signatures": visited,
                    "step_index": len(plan),
                }
            matches = [m.model_dump(mode="json") for m in res]
            working_ids = [m.candidate_id for m in res]
            history.append({"tool": "search_candidates", "status": "ok", "count": len(res)})
            audits.append({"event": "tool_executed", "tool": "search_candidates", "status": "ok"})
            return {
                "matches": matches,
                "working_candidate_ids": working_ids,
                "tool_history": history,
                "audit_events": audits,
                "visited_signatures": visited,
                "step_index": idx + 1,
            }

        if tool_name == "_execute_spec":
            spec = SearchSpecification.model_validate(args["spec"])
            res = self.toolkit.executor.execute_search(spec)
            matches = [m.model_dump(mode="json") for m in res]
            working_ids = [m.candidate_id for m in res]
            history.append({"tool": "search_candidates", "status": "ok", "count": len(res)})
            audits.append({"event": "tool_executed", "tool": "search_candidates", "status": "ok"})
            return {
                "matches": matches,
                "working_candidate_ids": working_ids,
                "tool_history": history,
                "audit_events": audits,
                "visited_signatures": visited,
                "step_index": idx + 1,
            }

        if tool_name == "_enrich_evidence_and_experience":
            target_ids = list(working_ids or [])[:5]
            topic = args.get("topic", "")
            for cid in target_ids:
                calc_res = self.tool_runner.execute("calculate_experience", {"candidate_id": cid})
                history.append({"tool": "calculate_experience", "status": calc_res.status, "candidate_id": cid, "error": calc_res.error})
                audits.append({"event": "tool_executed", "tool": "calculate_experience", "status": calc_res.status, "candidate_id": cid})
                if calc_res.status == "ok":
                    exp_map[cid] = calc_res.data
                elif calc_res.error:
                    errors.append(calc_res.error)

                ev_res = self.tool_runner.execute("get_resume_evidence", {"candidate_id": cid, "topic": topic, "limit": 4})
                history.append({"tool": "get_resume_evidence", "status": ev_res.status, "candidate_id": cid, "error": ev_res.error})
                audits.append({"event": "tool_executed", "tool": "get_resume_evidence", "status": ev_res.status, "candidate_id": cid})
                if ev_res.status == "ok":
                    evidence_map[cid] = ev_res.data.get("evidence", [])
                elif ev_res.error:
                    errors.append(ev_res.error)

            return {
                "evidence_by_candidate": evidence_map,
                "experience_by_candidate": exp_map,
                "tool_history": history,
                "audit_events": audits,
                "errors": errors,
                "visited_signatures": visited,
                "step_index": idx + 1,
            }

        # Standard tool invocation via timeout-guarded ToolRunner
        res = self.tool_runner.execute(tool_name, args)
        history.append(
            {
                "tool": tool_name,
                "status": res.status,
                "duration_ms": res.duration_ms,
                "count": res.data.get("count") if res.status == "ok" else None,
                "error": res.error,
            }
        )
        audits.append(
            {
                "event": "tool_executed",
                "tool": tool_name,
                "status": res.status,
                "error": res.error,
            }
        )

        if res.status != "ok":
            errors.append(f"{tool_name}: {res.error}")
            return {
                "tool_history": history,
                "audit_events": audits,
                "errors": errors,
                "visited_signatures": visited,
                "step_index": idx + 1,
            }

        if tool_name in ("search_skills", "filter_by_experience", "search_industry", "search_projects", "search_candidates"):
            working_ids = res.data.get("candidate_ids", [])
            if tool_name == "search_candidates":
                matches = res.data.get("matches", [])
        elif tool_name == "compare_candidates":
            comparison = res.data.get("comparison", [])
        elif tool_name == "generate_candidate_report":
            reports.append(res.data)

        return {
            "working_candidate_ids": working_ids,
            "matches": matches,
            "comparison": comparison,
            "reports": reports,
            "tool_history": history,
            "audit_events": audits,
            "visited_signatures": visited,
            "step_index": idx + 1,
        }

    def _route_after_tool_step(self, state: AutonomousWorkflowState) -> str:
        if state.get("awaiting_confirmation") or state.get("loop_stopped_reason"):
            return "synthesize"
        plan = state.get("plan") or []
        if state.get("step_index", 0) < len(plan):
            return "continue"
        return "synthesize"

    def _synthesize_research_answer(
        self,
        query: str,
        matches: list[dict[str, Any]],
        evidence_map: dict[str, list[dict[str, Any]]],
    ) -> str:
        """Produce a grounded, human-readable HR research answer using configured LLM or rich facts."""
        if not matches:
            return (
                "Found 0 verified candidate(s) matching all mandatory filters. "
                "Try broadening experience bounds or checking candidate profiles in Resume Repository."
            )

        candidate_briefs: list[dict[str, Any]] = []
        lines: list[str] = [f"Found {len(matches)} verified candidate(s):"]
        for m in matches[:8]:
            cid = m.get("candidate_id", "")
            row = self.db.get(CandidateProfileRecord, cid) if cid else None
            prof = CandidateProfile.model_validate_json(row.profile_json) if row else None
            skills = [s.name for s in prof.skills[:8]] if prof else []
            edu = [f"{e.degree or ''} {e.field_of_study or ''}".strip() for e in (prof.education if prof else [])]
            role = (
                f"{prof.experience[0].job_title or ''} @ {prof.experience[0].company or ''}".strip(" @")
                if prof and prof.experience
                else ""
            )
            ev_quotes = [
                f"[p.{e.get('page_number') or 1}] {e.get('quote', '')[:160]}"
                for e in (evidence_map.get(cid) or m.get("evidence") or [])[:2]
                if e.get("quote")
            ]
            brief = {
                "name": m.get("full_name") or "Unnamed",
                "years_full_time": m.get("total_full_time_years", 0.0),
                "location": prof.contact.location if prof else None,
                "latest_role": role or None,
                "skills": skills,
                "education": [x for x in edu if x],
                "evidence": ev_quotes,
            }
            candidate_briefs.append(brief)
            details = [f"{brief['years_full_time']} yrs"]
            if role:
                details.append(role)
            if skills:
                details.append("Skills: " + ", ".join(skills[:5]))
            if brief["education"]:
                details.append("Edu: " + ", ".join(brief["education"][:2]))
            lines.append(f"• {brief['name']} ({'; '.join(details)})")
            if ev_quotes:
                lines.append(f"  Evidence: {ev_quotes[0]}")

        deterministic_summary = "\n".join(lines)

        try:
            chain = self.llm_client.resolve_chain()
        except Exception:
            chain = []
        if not chain:
            return deterministic_summary

        class _SynthesizedAnswer(BaseModel):
            answer: str

        try:
            out, _ = self.llm_client.generate_structured(
                prompt_builder=lambda _fb: (
                    "You are an expert HR research assistant. Answer the recruiter's question concisely and helpfully "
                    "using ONLY the verified candidate facts and verbatim evidence quotes below. Never invent skills, dates, or candidates.\n"
                    f"Question: {query}\n"
                    f"Verified Candidates: {json.dumps(candidate_briefs, ensure_ascii=False)}\n"
                    'Return JSON only: {"answer": "..."}'
                ),
                schema_model=_SynthesizedAnswer,
                max_retries=1,
            )
            if out.answer.strip():
                return out.answer.strip()
        except Exception as exc:
            logger.info("LLM synthesis fell back to structured summary: %s", exc)
        return deterministic_summary

    def _node_synthesize(self, state: AutonomousWorkflowState) -> AutonomousWorkflowState:
        if state.get("needs_clarification"):
            questions = state.get("clarification_questions") or []
            return {"summary_text": "Clarification required: " + " ".join(questions)}

        if state.get("awaiting_confirmation"):
            pending = state.get("pending_confirmation") or {}
            return {"summary_text": pending.get("reason", "Awaiting human confirmation.")}

        matches = list(state.get("matches") or [])
        working_ids = state.get("working_candidate_ids") or []
        evidence_map = state.get("evidence_by_candidate") or {}
        exp_map = state.get("experience_by_candidate") or {}
        comparison = state.get("comparison") or []
        reports = state.get("reports") or []
        errors = state.get("errors") or []

        # Materialize match entries cleanly from verified DB records when multi-step tools narrowed working_ids
        if not matches and working_ids:
            for cid in working_ids:
                row = self.db.get(CandidateProfileRecord, cid)
                if row is None:
                    continue
                ev_list = evidence_map.get(cid, [])
                exp_info = exp_map.get(cid, {})
                yrs = exp_info.get("total_full_time_years", row.total_full_time_years)
                matches.append(
                    {
                        "candidate_id": cid,
                        "resume_id": row.resume_id,
                        "full_name": row.full_name,
                        "total_full_time_years": yrs,
                        "evidence": ev_list,
                        "explanation": f"Verified candidate ({yrs} yrs full-time) with {len(ev_list)} evidence item(s).",
                    }
                )
        # Ensure every match item carries its resume_id for instant Resume Preview navigation
        for m in matches:
            if not m.get("resume_id") and m.get("candidate_id"):
                cand_row = self.db.get(CandidateProfileRecord, m["candidate_id"])
                if cand_row and cand_row.resume_id:
                    m["resume_id"] = cand_row.resume_id

        if reports:
            summary = f"Generated {len(reports)} candidate report(s)."
        elif comparison:
            comp_lines = [f"Prepared comparison for {len(comparison)} candidate(s):"]
            for c in comparison:
                comp_lines.append(
                    f"• {c.get('full_name') or c.get('candidate_id')}: {c.get('total_full_time_years', 0)} yrs | "
                    f"Demonstrated: {', '.join(c.get('demonstrated_skills', [])[:6]) or 'none'} | "
                    f"Certs: {', '.join(c.get('certifications', [])[:4]) or 'none'}"
                )
            summary = "\n".join(comp_lines)
        elif errors and not matches:
            summary = f"Completed with tool errors ({'; '.join(errors)})."
        else:
            summary = self._synthesize_research_answer(
                state.get("corrected_query") or state["query"], matches, evidence_map
            )

        raw_suggs = state.get("spelling_suggestions") or []
        if raw_suggs:
            banner = format_spelling_banner([SpellingSuggestion.model_validate(s) for s in raw_suggs])
            if banner:
                summary = f"{banner}\n\n{summary}"

        return {"matches": matches, "summary_text": summary}

    def run(
        self,
        *,
        conversation_id: str,
        query: str,
        prior_spec: Optional[SearchSpecification] = None,
        prior_candidates: Optional[list[dict[str, Any]]] = None,
        pending_confirmation: Optional[dict[str, Any]] = None,
        confirmed: bool = False,
        provider_name: Optional[str] = None,
        max_steps: Optional[int] = None,
        execution_timeout_seconds: Optional[float] = None,
    ) -> AutonomousAgentResponse:
        """Execute the autonomous multi-step LangGraph workflow and persist audit logs."""
        step_cap = max_steps or self.settings.agent_max_steps
        initial: AutonomousWorkflowState = {
            "conversation_id": conversation_id,
            "query": query,
            "prior_spec": prior_spec.model_dump(mode="json") if prior_spec else None,
            "prior_candidates": prior_candidates or [],
            "pending_confirmation": pending_confirmation,
            "confirmed": confirmed,
            "plan": [],
            "step_index": 0,
            "max_steps": step_cap,
            "started_at": time.monotonic(),
            "execution_timeout_seconds": (
                execution_timeout_seconds
                if execution_timeout_seconds is not None
                else self.settings.agent_execution_timeout_seconds
            ),
            "visited_signatures": [],
            "tool_history": [],
            "audit_events": [],
            "errors": [],
        }
        if provider_name:
            initial["provider_used"] = provider_name

        recursion_limit = max(25, step_cap * 3 + 10)
        final = self._graph.invoke(initial, config={"recursion_limit": recursion_limit})
        spec = SearchSpecification.model_validate(final["specification"])

        # Persist tool & action audit trail to database
        for ev in final.get("audit_events") or []:
            self.db.add(
                AuditLog(
                    actor="autonomous_agent",
                    action=ev.get("event", "agent_action"),
                    resource_type="conversation",
                    resource_id=conversation_id,
                    details_json=json.dumps(ev, ensure_ascii=False),
                )
            )
        self.db.flush()

        if final.get("needs_clarification"):
            status_str = "needs_clarification"
        elif final.get("awaiting_confirmation"):
            status_str = "awaiting_confirmation"
        elif final.get("errors") and not final.get("matches") and not final.get("reports"):
            status_str = "failed"
        elif final.get("errors") or final.get("loop_stopped_reason"):
            status_str = "partial"
        else:
            status_str = "completed"

        return AutonomousAgentResponse(
            conversation_id=conversation_id,
            status=status_str,
            intent=spec.intent,
            specification=spec,
            needs_clarification=bool(final.get("needs_clarification", False)),
            clarification_questions=list(final.get("clarification_questions", [])),
            corrected_query=final.get("corrected_query"),
            spelling_suggestions=list(final.get("spelling_suggestions", [])),
            awaiting_confirmation=bool(final.get("awaiting_confirmation", False)),
            pending_confirmation=final.get("pending_confirmation"),
            matches=list(final.get("matches", [])),
            comparison=list(final.get("comparison", [])),
            reports=list(final.get("reports", [])),
            evidence_by_candidate=dict(final.get("evidence_by_candidate", {})),
            experience_by_candidate=dict(final.get("experience_by_candidate", {})),
            tool_history=list(final.get("tool_history", [])),
            errors=list(final.get("errors", [])),
            loop_stopped_reason=final.get("loop_stopped_reason"),
            provider_used=final.get("provider_used", "deterministic_parser"),
            summary_text=final.get("summary_text", ""),
        )
