"""Recruitment agent tools and safe timeout-guarded ToolRunner."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent.executor import (
    DeterministicQueryExecutor,
    _candidate_search_corpus,
    _contains_term,
    _contains_term_or_related,
    _has_strong_ai_ml_projects,
)
from agent.spec import ExperienceRange, MandatoryCriteria, SearchSpecification
from ai.embeddings.base import EmbeddingProvider
from ai.extraction.experience import compute_experience_summary
from ai.extraction.schema import CandidateProfile
from ai.rag.retriever import RAGRetriever, SearchFilters
from database.models import (
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    ResumeChunkRecord,
)

SENSITIVE_TOOLS = {"generate_candidate_report"}


class ToolCallResult(BaseModel):
    tool_name: str
    status: str  # ok | error | timeout | awaiting_confirmation
    data: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0


class RecruitmentToolkit:
    """Implements all 9 deterministic & RAG-backed HR recruitment tools."""

    def __init__(self, db: Session, embedding_provider: EmbeddingProvider) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.retriever = RAGRetriever(db, embedding_provider)
        self.executor = DeterministicQueryExecutor(db, embedding_provider)

    # 1. search_candidates
    def search_candidates(
        self,
        *,
        query: str = "",
        limit: int = 20,
        min_years: Optional[float] = None,
        max_years: Optional[float] = None,
    ) -> dict[str, Any]:
        spec = SearchSpecification(
            mandatory=MandatoryCriteria(
                experience_range=ExperienceRange(min_years=min_years, max_years=max_years)
                if (min_years is not None or max_years is not None)
                else None
            ),
            semantic_query=query,
        )
        matches = self.executor.execute_search(spec, limit=limit)
        return {
            "candidate_ids": [m.candidate_id for m in matches],
            "matches": [m.model_dump(mode="json") for m in matches],
            "count": len(matches),
        }

    # 2. filter_by_experience
    def filter_by_experience(
        self,
        *,
        min_years: Optional[float] = None,
        max_years: Optional[float] = None,
        exclude_internships: bool = False,
        candidate_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        stmt = select(CandidateProfileRecord).order_by(CandidateProfileRecord.total_full_time_years.desc())
        if candidate_ids is not None:
            if not candidate_ids:
                return {"candidate_ids": [], "candidates": [], "count": 0}
            stmt = stmt.where(CandidateProfileRecord.id.in_(candidate_ids))
        if min_years is not None:
            stmt = stmt.where(CandidateProfileRecord.total_full_time_years >= min_years)
        if max_years is not None:
            stmt = stmt.where(CandidateProfileRecord.total_full_time_years <= max_years)
        if exclude_internships:
            stmt = stmt.where(CandidateProfileRecord.total_full_time_months > 0)

        items: list[dict[str, Any]] = []
        offset = 0
        while True:
            rows = self.db.execute(stmt.offset(offset).limit(250)).scalars().all()
            if not rows:
                break
            for r in rows:
                items.append(
                    {
                        "candidate_id": r.id,
                        "full_name": r.full_name,
                        "total_full_time_years": r.total_full_time_years,
                        "total_full_time_months": r.total_full_time_months,
                    }
                )
            if len(rows) < 250:
                break
            offset += len(rows)
        return {
            "candidate_ids": [i["candidate_id"] for i in items],
            "candidates": items,
            "count": len(items),
        }

    # 3. search_skills
    def search_skills(
        self,
        *,
        skills: list[str],
        competency_type: Optional[str] = None,
        match_all: bool = True,
        candidate_ids: Optional[list[str]] = None,
        related_terms: Optional[dict[str, list[str]]] = None,
    ) -> dict[str, Any]:
        if candidate_ids is not None and not candidate_ids:
            return {"candidate_ids": [], "matches": {}, "count": 0}

        stmt = select(CandidateProfileRecord)
        if candidate_ids is not None:
            stmt = stmt.where(CandidateProfileRecord.id.in_(candidate_ids))

        matched_ids: list[str] = []
        skill_details: dict[str, list[dict[str, Any]]] = {}
        offset = 0
        while True:
            rows = self.db.execute(stmt.offset(offset).limit(250)).scalars().all()
            if not rows:
                break
            batch_ids = [r.id for r in rows]
            all_sk_rows = (
                self.db.execute(
                    select(CandidateSkillRecord).where(CandidateSkillRecord.candidate_id.in_(batch_ids))
                )
                .scalars()
                .all()
            )
            sk_by_cand: dict[str, list[CandidateSkillRecord]] = {}
            for sr in all_sk_rows:
                sk_by_cand.setdefault(sr.candidate_id, []).append(sr)

            for r in rows:
                sk_rows = sk_by_cand.get(r.id, [])
                corpus: Optional[str] = None

                hit_list: list[dict[str, Any]] = []
                missing = False
                for target in skills:
                    t_norm = target.strip().lower()
                    alts = [t_norm, *(w.lower() for w in (related_terms or {}).get(t_norm, []))]
                    db_hits = [
                        sr
                        for sr in sk_rows
                        if sr.normalized_name in alts
                        and (competency_type is None or sr.competency_type == competency_type)
                    ]
                    if db_hits:
                        hit_list.append({"skill": target, "competency_type": db_hits[0].competency_type})
                    elif competency_type is None:
                        if corpus is None:
                            prof = CandidateProfile.model_validate(json.loads(r.profile_json))
                            corpus = _candidate_search_corpus(prof, [])
                        if _contains_term_or_related(corpus, t_norm, related_terms)[0]:
                            hit_list.append({"skill": target, "competency_type": "text_mention"})
                        else:
                            missing = True
                    else:
                        missing = True

                if (match_all and not missing and skills) or (not match_all and hit_list):
                    matched_ids.append(r.id)
                    skill_details[r.id] = hit_list

            if len(rows) < 250:
                break
            offset += len(rows)

        return {"candidate_ids": matched_ids, "matches": skill_details, "count": len(matched_ids)}

    # 4. search_industry
    def search_industry(
        self,
        *,
        industries: list[str],
        candidate_ids: Optional[list[str]] = None,
        related_terms: Optional[dict[str, list[str]]] = None,
    ) -> dict[str, Any]:
        if candidate_ids is not None and not candidate_ids:
            return {"candidate_ids": [], "industries_by_candidate": {}, "count": 0}

        stmt = select(CandidateProfileRecord)
        if candidate_ids is not None:
            stmt = stmt.where(CandidateProfileRecord.id.in_(candidate_ids))

        matched_ids: list[str] = []
        by_cand: dict[str, list[str]] = {}
        offset = 0
        while True:
            rows = self.db.execute(stmt.offset(offset).limit(250)).scalars().all()
            if not rows:
                break
            batch_ids = [r.id for r in rows]
            all_exp_rows = (
                self.db.execute(
                    select(CandidateExperienceRecord).where(CandidateExperienceRecord.candidate_id.in_(batch_ids))
                )
                .scalars()
                .all()
            )
            exp_by_cand: dict[str, list[CandidateExperienceRecord]] = {}
            for er in all_exp_rows:
                exp_by_cand.setdefault(er.candidate_id, []).append(er)

            for r in rows:
                exp_rows = exp_by_cand.get(r.id, [])
                exp_inds = {e.industry.strip().lower() for e in exp_rows if e.industry}
                prof_inds: Optional[set[str]] = None
                corpus: Optional[str] = None

                found: list[str] = []
                for ind in industries:
                    ind_l = ind.strip().lower()
                    if ind_l in exp_inds:
                        found.append(ind)
                        continue
                    if prof_inds is None:
                        prof = CandidateProfile.model_validate(json.loads(r.profile_json))
                        prof_inds = {i.value.strip().lower() for i in prof.industries}
                        corpus = _candidate_search_corpus(prof, [])
                    assert corpus is not None
                    if ind_l in prof_inds or _contains_term_or_related(corpus, ind_l, related_terms)[0]:
                        found.append(ind)
                if len(found) == len(industries) and industries:
                    matched_ids.append(r.id)
                    by_cand[r.id] = found

            if len(rows) < 250:
                break
            offset += len(rows)

        return {"candidate_ids": matched_ids, "industries_by_candidate": by_cand, "count": len(matched_ids)}

    # 5. search_projects
    def search_projects(
        self,
        *,
        query: str = "",
        require_ai_ml: bool = False,
        candidate_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if candidate_ids is not None and not candidate_ids:
            return {"candidate_ids": [], "projects_by_candidate": {}, "count": 0}

        stmt = select(CandidateProfileRecord)
        if candidate_ids is not None:
            stmt = stmt.where(CandidateProfileRecord.id.in_(candidate_ids))

        rag_hits = (
            self.retriever.search(query, mode="hybrid", filters=SearchFilters(section="projects"), limit=30)
            if query.strip()
            else None
        )
        rag_cand_ids = {item.candidate_id for item in rag_hits.items} if rag_hits else set()

        matched_ids: list[str] = []
        proj_map: dict[str, list[dict[str, Any]]] = {}
        offset = 0
        while True:
            rows = self.db.execute(stmt.offset(offset).limit(250)).scalars().all()
            if not rows:
                break
            proj_by_cand: dict[str, list[CandidateProjectRecord]] = {}
            if not require_ai_ml:
                batch_ids = [r.id for r in rows]
                all_proj_rows = (
                    self.db.execute(
                        select(CandidateProjectRecord).where(CandidateProjectRecord.candidate_id.in_(batch_ids))
                    )
                    .scalars()
                    .all()
                )
                for pr in all_proj_rows:
                    proj_by_cand.setdefault(pr.candidate_id, []).append(pr)

            for r in rows:
                if require_ai_ml:
                    prof = CandidateProfile.model_validate(json.loads(r.profile_json))
                    ok_ai, cites = _has_strong_ai_ml_projects(prof)
                    if ok_ai:
                        matched_ids.append(r.id)
                        proj_map[r.id] = [{"quote": c.quote, "page_number": c.page_number} for c in cites]
                    continue

                proj_rows = proj_by_cand.get(r.id, [])
                matching_projs: list[dict[str, Any]] = []
                for p in proj_rows:
                    blob = " ".join([p.name, p.description or "", p.technologies_json]).lower()
                    if not query.strip() or any(
                        _contains_term(blob, tok) for tok in query.lower().split() if len(tok) >= 2
                    ):
                        matching_projs.append(
                            {"name": p.name, "description": p.description, "page_number": p.page_number}
                        )
                if matching_projs or r.id in rag_cand_ids:
                    matched_ids.append(r.id)
                    proj_map[r.id] = matching_projs

            if len(rows) < 250:
                break
            offset += len(rows)

        return {"candidate_ids": matched_ids, "projects_by_candidate": proj_map, "count": len(matched_ids)}

    # 6. calculate_experience
    def calculate_experience(self, *, candidate_id: str) -> dict[str, Any]:
        row = self.db.get(CandidateProfileRecord, candidate_id)
        if row is None:
            raise ValueError(f"Candidate '{candidate_id}' not found.")
        profile = CandidateProfile.model_validate(json.loads(row.profile_json))
        summary = compute_experience_summary(profile.experience)
        data = summary.model_dump(mode="json")
        if row.total_full_time_months > data["total_full_time_months"]:
            data["total_full_time_months"] = row.total_full_time_months
            data["total_full_time_years"] = row.total_full_time_years
        return {
            "candidate_id": candidate_id,
            "full_name": row.full_name,
            **data,
        }

    # 7. compare_candidates
    def compare_candidates(self, *, candidate_ids: list[str]) -> dict[str, Any]:
        rows = self.executor.execute_compare(candidate_ids)
        return {"comparison": rows, "count": len(rows)}

    # 8. get_resume_evidence
    def get_resume_evidence(
        self,
        *,
        candidate_id: str,
        topic: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        row = self.db.get(CandidateProfileRecord, candidate_id)
        if row is None:
            raise ValueError(f"Candidate '{candidate_id}' not found.")
        profile = CandidateProfile.model_validate(json.loads(row.profile_json))

        evidence_items: list[dict[str, Any]] = []
        # Gather structured verbatim evidence from profile
        for exp in profile.experience:
            for ev in exp.evidence:
                evidence_items.append(
                    {"quote": ev.quote, "page_number": ev.page_number, "section": "experience", "source": "profile"}
                )
        for proj in profile.projects:
            for ev in proj.evidence:
                evidence_items.append(
                    {"quote": ev.quote, "page_number": ev.page_number, "section": "projects", "source": "profile"}
                )
        for ld in profile.leadership_experience:
            for ev in ld.evidence:
                evidence_items.append(
                    {"quote": ev.quote, "page_number": ev.page_number, "section": "leadership", "source": "profile"}
                )

        # Gather chunk-level evidence from DB
        chunk_rows = (
            self.db.execute(
                select(ResumeChunkRecord)
                .where(ResumeChunkRecord.candidate_id == candidate_id)
                .order_by(ResumeChunkRecord.chunk_index)
                .limit(20)
            )
            .scalars()
            .all()
        )
        for ch in chunk_rows:
            if not topic.strip() or any(
                tok in ch.content.lower() for tok in topic.lower().split() if len(tok) >= 2
            ):
                evidence_items.append(
                    {
                        "quote": ch.content[:240],
                        "page_number": ch.page_number,
                        "section": ch.section,
                        "source": "resume_chunk",
                    }
                )

        return {
            "candidate_id": candidate_id,
            "full_name": row.full_name,
            "evidence": evidence_items[:limit],
            "uncertain_items": [u.model_dump(mode="json") for u in profile.uncertain_items],
            "missing_information": profile.missing_information,
        }

    # 9. generate_candidate_report (sensitive / confirmation-gated)
    def generate_candidate_report(
        self,
        *,
        candidate_id: str,
        requirement: str = "",
    ) -> dict[str, Any]:
        row = self.db.get(CandidateProfileRecord, candidate_id)
        if row is None:
            raise ValueError(f"Candidate '{candidate_id}' not found.")
        profile = CandidateProfile.model_validate(json.loads(row.profile_json))
        exp_calc = self.calculate_experience(candidate_id=candidate_id)
        ev_data = self.get_resume_evidence(candidate_id=candidate_id, topic=requirement, limit=5)

        return {
            "candidate_id": candidate_id,
            "full_name": profile.contact.full_name,
            "requirement": requirement,
            "experience_summary": exp_calc,
            "demonstrated_skills": [s.name for s in profile.skills if s.competency_type == "demonstrated"],
            "claimed_skills": [s.name for s in profile.skills if s.competency_type == "claimed"],
            "certifications": [c.name for c in profile.certifications],
            "industries": [i.value for i in profile.industries],
            "leadership": [ld.scope for ld in profile.leadership_experience],
            "cloud_platforms": [cl.platform for cl in profile.cloud_and_deployment],
            "supporting_evidence": ev_data["evidence"],
            "uncertain_items": ev_data["uncertain_items"],
            "missing_information": profile.missing_information,
            "human_review_required": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def tool_map(self) -> dict[str, Callable[..., dict[str, Any]]]:
        return {
            "search_candidates": self.search_candidates,
            "filter_by_experience": self.filter_by_experience,
            "search_skills": self.search_skills,
            "search_industry": self.search_industry,
            "search_projects": self.search_projects,
            "calculate_experience": self.calculate_experience,
            "compare_candidates": self.compare_candidates,
            "get_resume_evidence": self.get_resume_evidence,
            "generate_candidate_report": self.generate_candidate_report,
        }


class ToolRunner:
    """Executes toolkit functions with timeouts, exception handling, and zero fabricated results."""

    def __init__(self, toolkit: RecruitmentToolkit, *, timeout_seconds: float = 10.0) -> None:
        self.toolkit = toolkit
        self.timeout_seconds = timeout_seconds

    def execute(self, tool_name: str, args: dict[str, Any]) -> ToolCallResult:
        tools = self.toolkit.tool_map()
        if tool_name not in tools:
            return ToolCallResult(
                tool_name=tool_name,
                status="error",
                error=f"Unknown tool '{tool_name}'.",
            )

        fn = tools[tool_name]
        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn, **args)
                result = future.result(timeout=self.timeout_seconds)
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return ToolCallResult(
                tool_name=tool_name,
                status="ok",
                data=result,
                duration_ms=elapsed,
            )
        except FuturesTimeout:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return ToolCallResult(
                tool_name=tool_name,
                status="timeout",
                error=f"Tool '{tool_name}' exceeded timeout ({self.timeout_seconds}s).",
                duration_ms=elapsed,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return ToolCallResult(
                tool_name=tool_name,
                status="error",
                error=str(exc),
                duration_ms=elapsed,
            )

