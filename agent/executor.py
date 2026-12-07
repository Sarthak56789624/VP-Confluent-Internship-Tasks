"""Deterministic safe search specification compiler, evaluator, and evidence explainer."""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent.spec import BooleanNode, SearchSpecification
from ai.embeddings.base import EmbeddingProvider
from ai.extraction.schema import CandidateProfile
from ai.rag.retriever import RAGRetriever, SearchFilters
from database.models import CandidateProfileRecord, ResumeChunkRecord

AI_ML_TERMS = {
    "ai", "machine learning", "deep learning", "pytorch", "tensorflow",
    "nlp", "llm", "rag", "computer vision", "scikit-learn", "ml",
}
CLOUD_PLATFORMS = {"aws", "azure", "gcp", "google cloud", "kubernetes", "eks", "aks", "gke", "docker", "terraform", "ecs", "lambda"}


class EvidenceCitation(BaseModel):
    quote: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    source: str = "profile"


class CandidateMatchResult(BaseModel):
    candidate_id: str
    resume_id: Optional[str] = None
    full_name: Optional[str] = None
    total_full_time_years: float = 0.0
    score: float = 0.0
    matched_mandatory: list[str] = Field(default_factory=list)
    matched_preferred: list[str] = Field(default_factory=list)
    missing_preferred: list[str] = Field(default_factory=list)
    uncertain_flags: list[str] = Field(default_factory=list)
    evidence: list[EvidenceCitation] = Field(default_factory=list)
    explanation: str = ""


class ReasoningResponse(BaseModel):
    conversation_id: str
    intent: str
    specification: SearchSpecification
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    corrected_query: Optional[str] = None
    spelling_suggestions: list[dict] = Field(default_factory=list)
    matches: list[CandidateMatchResult] = Field(default_factory=list)
    comparison: list[dict] = Field(default_factory=list)
    provider_used: str = "deterministic"
    summary_text: str = ""


def _candidate_search_corpus(profile: CandidateProfile, chunk_texts: list[str]) -> str:
    parts: list[str] = []
    if profile.contact.full_name:
        parts.append(profile.contact.full_name)
    if profile.contact.location:
        parts.append(profile.contact.location)
    parts.extend(s.name for s in profile.skills)
    for edu in profile.education:
        if edu.degree:
            parts.append(edu.degree)
        if edu.field_of_study:
            parts.append(edu.field_of_study)
        if edu.institution:
            parts.append(edu.institution)
    for exp in profile.experience:
        if exp.company:
            parts.append(exp.company)
        if exp.job_title:
            parts.append(exp.job_title)
        if exp.industry:
            parts.append(exp.industry)
        parts.extend(exp.responsibilities)
        parts.extend(exp.tools_used)
    for proj in profile.projects:
        parts.append(proj.name)
        if proj.description:
            parts.append(proj.description)
        parts.extend(proj.technologies)
        parts.extend(proj.outcomes)
    for cert in profile.certifications:
        parts.append(cert.name)
    parts.extend(i.value for i in profile.industries)
    parts.extend(t.value for t in profile.tools_and_technologies)
    parts.extend(ld.scope for ld in profile.leadership_experience)
    for cl in profile.cloud_and_deployment:
        parts.append(cl.platform)
        parts.extend(cl.services_and_tools)
        if cl.description:
            parts.append(cl.description)
    parts.extend(a.value for a in profile.achievements)
    parts.extend(chunk_texts)
    return re.sub(r"\s+", " ", " ".join(parts)).lower()


def _contains_term(corpus_lower: str, term: str) -> bool:
    t = re.sub(r"'s\b", "", term.strip().lower()).strip()
    if not t:
        return False
    aliases = [t]
    if t == "reactjs":
        aliases.append("react")
    elif t == "react":
        aliases.append("reactjs")
    elif t == "nodejs":
        aliases.append("node")
    elif t == "gcp":
        aliases.append("google cloud")
    # Handle common singular/plural word inflection cleanly
    if len(t) >= 4:
        if t.endswith("s"):
            aliases.append(t[:-1])
        else:
            aliases.append(t + "s")
    if any(bool(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", corpus_lower)) for a in aliases):
        return True
    # Bounded fuzzy word match for single-token human typos (e.g. "businees", "anaylst", "jvaa", "shrwan")
    if " " not in t and len(t) >= 4:
        min_ratio = 0.80 if len(t) >= 5 else 0.78
        for word in set(re.findall(r"[a-z0-9+#.-]{3,}", corpus_lower)):
            if abs(len(word) - len(t)) <= 2 and SequenceMatcher(None, t, word).ratio() >= min_ratio:
                return True
    return False


def _contains_term_or_related(
    corpus_lower: str,
    term: str,
    related_map: Optional[dict[str, list[str]]] = None,
) -> tuple[bool, Optional[str]]:
    """Return (matched, matched_variant) checking the term first and then detected related words."""
    if _contains_term(corpus_lower, term):
        return True, term
    if not related_map:
        return False, None
    key = term.strip().lower()
    variants = list(related_map.get(key, []))
    # Also check prefix/singular variants if key is inflected
    if not variants and key.endswith("s") and len(key) >= 4:
        variants = list(related_map.get(key[:-1], []))
    for alt in variants:
        if alt and alt.lower() != key and _contains_term(corpus_lower, alt):
            return True, alt
    return False, None


def evaluate_boolean_node(node: BooleanNode, corpus_lower: str) -> bool:
    """Deterministically evaluate AND / OR / NOT / TERM AST against candidate text."""
    if node.op == "TERM":
        return _contains_term(corpus_lower, node.term or "")
    if node.op == "NOT":
        return not evaluate_boolean_node(node.children[0], corpus_lower)
    if node.op == "AND":
        return all(evaluate_boolean_node(child, corpus_lower) for child in node.children)
    if node.op == "OR":
        return any(evaluate_boolean_node(child, corpus_lower) for child in node.children)
    return False


def _has_leadership(profile: CandidateProfile, corpus_lower: str) -> tuple[bool, list[EvidenceCitation]]:
    cites: list[EvidenceCitation] = []
    for ld in profile.leadership_experience:
        ev = ld.evidence[0] if ld.evidence else None
        cites.append(
            EvidenceCitation(
                quote=ev.quote if ev else ld.scope,
                page_number=ev.page_number if ev else None,
                section="experience",
                source="leadership_experience",
            )
        )
    if cites:
        return True, cites
    for exp in profile.experience:
        for resp in exp.responsibilities:
            if re.search(r"\b(?:led|managed?|supervised|mentored|head(?:ed)?|direct(?:ed)?)\b.*\b(?:team|engineers|developers|staff|reports)\b", resp, re.I):
                cites.append(
                    EvidenceCitation(
                        quote=resp,
                        page_number=exp.evidence[0].page_number if exp.evidence else None,
                        section="experience",
                        source="experience.responsibilities",
                    )
                )
    return bool(cites), cites


def _has_cloud_deployment(profile: CandidateProfile, corpus_lower: str) -> tuple[bool, list[EvidenceCitation]]:
    cites: list[EvidenceCitation] = []
    for cl in profile.cloud_and_deployment:
        ev = cl.evidence[0] if cl.evidence else None
        cites.append(
            EvidenceCitation(
                quote=ev.quote if ev else f"{cl.platform}: {', '.join(cl.services_and_tools)}",
                page_number=ev.page_number if ev else None,
                section="experience",
                source="cloud_and_deployment",
            )
        )
    if cites:
        return True, cites
    # Check experience/projects for cloud deployment mentions
    for exp in profile.experience:
        for resp in exp.responsibilities:
            if any(_contains_term(resp.lower(), p) for p in CLOUD_PLATFORMS) and re.search(
                r"\b(?:deploy|deployed|deployment|production|infra|eks|aks|gke|cluster|cloud)\b", resp, re.I
            ):
                cites.append(
                    EvidenceCitation(
                        quote=resp,
                        page_number=exp.evidence[0].page_number if exp.evidence else None,
                        section="experience",
                        source="experience.responsibilities",
                    )
                )
    return bool(cites), cites


def _has_strong_ai_ml_projects(profile: CandidateProfile) -> tuple[bool, list[EvidenceCitation]]:
    cites: list[EvidenceCitation] = []
    for proj in profile.projects:
        blob = " ".join([proj.name, proj.description or "", *proj.technologies, *proj.outcomes]).lower()
        if any(_contains_term(blob, t) for t in AI_ML_TERMS):
            ev = proj.evidence[0] if proj.evidence else None
            cites.append(
                EvidenceCitation(
                    quote=ev.quote if ev else f"{proj.name}: {proj.description or ''}".strip(),
                    page_number=ev.page_number if ev else None,
                    section="projects",
                    source="projects",
                )
            )
    return bool(cites), cites


class DeterministicQueryExecutor:
    """Safely executes validated SearchSpecifications over SQLAlchemy + RAGRetriever."""

    def __init__(self, db: Session, embedding_provider: EmbeddingProvider) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.retriever = RAGRetriever(db, embedding_provider)

    def _prefilter_candidate_batches(self, spec: SearchSpecification, *, batch_size: int = 100):
        """Yield batches of candidate ORM records matching safe parameterized SQL bounds."""
        stmt = select(CandidateProfileRecord).order_by(CandidateProfileRecord.total_full_time_years.desc())
        exp_rng = spec.mandatory.experience_range
        if exp_rng is not None:
            if exp_rng.min_years is not None:
                stmt = stmt.where(CandidateProfileRecord.total_full_time_years >= exp_rng.min_years)
            if exp_rng.max_years is not None:
                stmt = stmt.where(CandidateProfileRecord.total_full_time_years <= exp_rng.max_years)

        offset = 0
        while True:
            rows = self.db.execute(stmt.offset(offset).limit(batch_size)).scalars().all()
            if not rows:
                break
            yield rows
            if len(rows) < batch_size:
                break
            offset += len(rows)

    def _prefilter_candidates(self, spec: SearchSpecification, *, batch_size: int = 100):
        """Yield candidate ORM records matching safe parameterized SQL bounds in batches."""
        for rows in self._prefilter_candidate_batches(spec, batch_size=batch_size):
            for row in rows:
                yield row

    def _chunks_for_batch(self, candidate_ids: list[str]) -> dict[str, list[str]]:
        """Batch-load up to 20 chunk texts per candidate without N+1 queries."""
        by_cand: dict[str, list[str]] = {}
        if not candidate_ids:
            return by_cand
        rows = (
            self.db.execute(
                select(ResumeChunkRecord.candidate_id, ResumeChunkRecord.content)
                .where(ResumeChunkRecord.candidate_id.in_(candidate_ids))
                .order_by(ResumeChunkRecord.candidate_id, ResumeChunkRecord.chunk_index)
            )
            .all()
        )
        for cid, content in rows:
            lst = by_cand.setdefault(cid, [])
            if len(lst) < 20:
                lst.append(content)
        return by_cand

    def _candidate_chunks(self, candidate_id: str, query: str) -> tuple[list[str], dict[str, tuple[int, str, str]]]:
        """Retrieve relevant chunks for a candidate (bounded)."""
        rows = (
            self.db.execute(
                select(ResumeChunkRecord)
                .where(ResumeChunkRecord.candidate_id == candidate_id)
                .order_by(ResumeChunkRecord.chunk_index)
                .limit(20)
            )
            .scalars()
            .all()
        )
        texts = [r.content for r in rows]
        meta_map = {r.id: (r.page_number, r.section, r.content) for r in rows}
        return texts, meta_map

    def _iter_prefiltered_with_chunks(self, spec: SearchSpecification, *, batch_size: int = 100):
        """Yield (candidate_row, chunk_texts) while batch-loading chunks to avoid N+1 SQL queries."""
        for batch_rows in self._prefilter_candidate_batches(spec, batch_size=batch_size):
            chunks_by_cand = self._chunks_for_batch([r.id for r in batch_rows])
            for row in batch_rows:
                yield row, chunks_by_cand.get(row.id, [])

    def execute_search(self, spec: SearchSpecification, *, limit: int = 20) -> list[CandidateMatchResult]:
        """Evaluate SearchSpecification deterministically with RAG semantic evidence."""
        # Collect semantic RAG chunk scores first (bounded pool, never loads full DB)
        rag_page = (
            self.retriever.search(spec.semantic_query, mode="hybrid", limit=50)
            if spec.semantic_query.strip()
            else None
        )
        rag_scores_by_cand: dict[str, float] = {}
        rag_cites_by_cand: dict[str, list[EvidenceCitation]] = {}
        if rag_page is not None:
            for item in rag_page.items:
                rag_scores_by_cand[item.candidate_id] = max(
                    rag_scores_by_cand.get(item.candidate_id, 0.0), item.score
                )
                rag_cites_by_cand.setdefault(item.candidate_id, []).append(
                    EvidenceCitation(
                        quote=item.content[:220],
                        page_number=item.page_number,
                        section=item.section,
                        source="rag_chunk",
                    )
                )

        matches: list[CandidateMatchResult] = []
        soft_matches: list[tuple[int, float, CandidateMatchResult]] = []
        for row, chunk_texts in self._iter_prefiltered_with_chunks(spec):
            profile = CandidateProfile.model_validate(json.loads(row.profile_json))
            corpus = _candidate_search_corpus(profile, chunk_texts)

            # 1. Evaluate Exclusions (NOT)
            excluded_hit = False
            if spec.excluded.exclude_internships and row.total_full_time_months == 0 and any(
                e.is_internship for e in profile.experience
            ):
                excluded_hit = True
            for ex_sk in spec.excluded.skills:
                if _contains_term(corpus, ex_sk):
                    excluded_hit = True
            for ex_ind in spec.excluded.industries:
                if _contains_term(corpus, ex_ind):
                    excluded_hit = True
            for ex_title in spec.excluded.job_titles:
                if any(_contains_term((e.job_title or "").lower(), ex_title) for e in profile.experience):
                    excluded_hit = True
            for ex_kw in spec.excluded.keywords:
                if _contains_term(corpus, ex_kw):
                    excluded_hit = True
            if excluded_hit:
                continue

            # 2. Evaluate Mandatory Criteria
            matched_mandatory: list[str] = []
            evidence: list[EvidenceCitation] = []
            passed_mandatory = True

            exp_rng = spec.mandatory.experience_range
            if exp_rng is not None:
                yrs = row.total_full_time_years
                if exp_rng.min_years is not None and yrs < exp_rng.min_years:
                    passed_mandatory = False
                if exp_rng.max_years is not None and yrs > exp_rng.max_years:
                    passed_mandatory = False
                if passed_mandatory:
                    if exp_rng.approximate_target is not None:
                        matched_mandatory.append(
                            f"Experience ~{exp_rng.approximate_target} yrs ({yrs} yrs)"
                        )
                    else:
                        matched_mandatory.append(f"Experience {yrs} yrs within requested range")

            if passed_mandatory and spec.mandatory.boolean_expr is not None:
                if evaluate_boolean_node(spec.mandatory.boolean_expr, corpus):
                    matched_mandatory.append("Matched boolean requirement expression")
                else:
                    passed_mandatory = False

            for req_sk in spec.mandatory.skills:
                ok_sk, matched_sk = _contains_term_or_related(corpus, req_sk, spec.related_terms)
                if ok_sk:
                    label = (
                        f"Skill: {req_sk} (related: {matched_sk})"
                        if matched_sk and matched_sk.lower() != req_sk.lower()
                        else f"Skill: {req_sk}"
                    )
                    matched_mandatory.append(label)
                    for sk in profile.skills:
                        if sk.name.lower() in {req_sk.lower(), (matched_sk or "").lower()} and sk.evidence:
                            ev = sk.evidence[0]
                            evidence.append(
                                EvidenceCitation(
                                    quote=ev.quote,
                                    page_number=ev.page_number,
                                    section="skills",
                                    source=f"skill({sk.competency_type})",
                                )
                            )
                else:
                    passed_mandatory = False

            for req_ind in spec.mandatory.industries:
                ok_ind, matched_ind = _contains_term_or_related(corpus, req_ind, spec.related_terms)
                if ok_ind:
                    label = (
                        f"Industry: {req_ind} (related: {matched_ind})"
                        if matched_ind and matched_ind.lower() != req_ind.lower()
                        else f"Industry: {req_ind}"
                    )
                    matched_mandatory.append(label)
                else:
                    passed_mandatory = False

            for req_cert in spec.mandatory.certifications:
                ok_cert, matched_cert = _contains_term_or_related(corpus, req_cert, spec.related_terms)
                if ok_cert:
                    label = (
                        f"Certification: {req_cert} (related: {matched_cert})"
                        if matched_cert and matched_cert.lower() != req_cert.lower()
                        else f"Certification: {req_cert}"
                    )
                    matched_mandatory.append(label)
                else:
                    passed_mandatory = False

            if passed_mandatory and spec.mandatory.require_leadership:
                ok_lead, lead_cites = _has_leadership(profile, corpus)
                if ok_lead:
                    matched_mandatory.append("Team leadership / management experience")
                    evidence.extend(lead_cites[:2])
                else:
                    passed_mandatory = False

            if passed_mandatory and spec.mandatory.require_cloud_deployment:
                ok_cloud, cloud_cites = _has_cloud_deployment(profile, corpus)
                if ok_cloud:
                    matched_mandatory.append("Cloud deployment experience")
                    evidence.extend(cloud_cites[:2])
                else:
                    passed_mandatory = False

            if passed_mandatory and spec.mandatory.require_strong_ai_ml_projects:
                ok_proj, proj_cites = _has_strong_ai_ml_projects(profile)
                if ok_proj:
                    matched_mandatory.append("Strong AI/ML projects")
                    evidence.extend(proj_cites[:2])
                else:
                    passed_mandatory = False

            # Handle general free-text / domain / name searches when no structured mandatory criteria were parsed
            has_structured_mandatory = any(
                [
                    spec.mandatory.skills,
                    spec.mandatory.industries,
                    spec.mandatory.certifications,
                    spec.mandatory.boolean_expr is not None,
                    spec.mandatory.experience_range is not None,
                    spec.mandatory.require_leadership,
                    spec.mandatory.require_cloud_deployment,
                    spec.mandatory.require_strong_ai_ml_projects,
                    spec.missing_preferred_only,
                ]
            )
            is_browse_all = bool(
                re.search(
                    r"\b(?:all\s+(?:candidates|resumes|profiles)|overview|list\s+all)\b",
                    spec.semantic_query,
                    re.I,
                )
            )
            stop_words = {
                "find", "show", "me", "who", "with", "have", "has", "for", "the", "and",
                "or", "are", "all", "about", "tell", "candidate", "candidates", "resume",
                "resumes", "reume", "cv", "cvs", "profile", "profiles", "skill", "skills",
                "experience", "experiences", "work", "worked", "working", "any", "give",
                "list", "between", "years", "year", "yrs", "yr", "detail", "details",
                "info", "information", "knows", "know", "person", "people", "want", "need",
                "please", "pls", "plz", "kindly", "looking", "look", "provide", "send", "get",
                "of", "in", "on", "at", "to", "from", "by", "as", "is", "am", "was", "were",
                "be", "been", "being", "do", "does", "did", "can", "could", "would", "should",
                "will", "may", "might", "must", "shall", "an", "if", "so", "but", "not",
                "my", "your", "our", "their", "his", "her", "this", "that", "these", "those",
                "you", "we", "they", "share", "fetch", "bring", "check", "search", "see",
                "open", "view", "display", "select", "pick", "recommend", "suggest",
                "pdf", "pdfs", "file", "files", "document", "documents", "name", "named",
                "called", "role", "roles", "job", "jobs", "position", "positions",
                "suitable", "appropriate", "matching", "match", "mistake", "spelling",
                "error", "word", "words", "related",
            }
            norm_sem_query = re.sub(r"'s\b", "", spec.semantic_query.lower())
            free_tokens = [
                t
                for t in re.findall(r"[a-zA-Z0-9+#.]{2,}", norm_sem_query)
                if t not in stop_words and not t.isdigit()
            ]
            matched_free_tokens: list[str] = []
            soft_candidate = False
            rag_hit_score = rag_scores_by_cand.get(row.id, 0.0)
            if not has_structured_mandatory and free_tokens and not is_browse_all:
                for tok in free_tokens:
                    ok_tok, matched_alt = _contains_term_or_related(corpus, tok, spec.related_terms)
                    if ok_tok:
                        matched_free_tokens.append(matched_alt or tok)
                min_required = len(free_tokens) if len(free_tokens) <= 2 else max(2, (len(free_tokens) + 1) // 2)
                if len(matched_free_tokens) < min_required and rag_hit_score < 0.35:
                    passed_mandatory = False
                    if matched_free_tokens or rag_hit_score >= 0.25:
                        soft_candidate = True
                elif matched_free_tokens:
                    matched_mandatory.append("Matched: " + ", ".join(matched_free_tokens[:5]))

            if not passed_mandatory and not soft_candidate:
                continue

            # 3. Evaluate Preferred & Optional Criteria
            matched_pref: list[str] = []
            missing_pref: list[str] = []
            for p_sk in spec.preferred.skills:
                if _contains_term(corpus, p_sk):
                    matched_pref.append(p_sk)
                else:
                    missing_pref.append(p_sk)
            for p_ind in spec.preferred.industries:
                if _contains_term(corpus, p_ind):
                    matched_pref.append(p_ind)
                else:
                    missing_pref.append(p_ind)
            for p_cert in spec.preferred.certifications:
                if _contains_term(corpus, p_cert):
                    matched_pref.append(p_cert)
                else:
                    missing_pref.append(p_cert)

            if spec.missing_preferred_only and not missing_pref:
                continue

            # Add RAG chunk citations if no structured evidence was collected yet
            if not evidence and row.id in rag_cites_by_cand:
                evidence.extend(rag_cites_by_cand[row.id][:2])

            # Score: mandatory pass base + preferred ratio + lexical/RAG semantic + approximate closeness
            keyword_bonus = 0.35 * len(matched_free_tokens)
            score = 1.0 + 0.25 * len(matched_pref) + 0.5 * rag_scores_by_cand.get(row.id, 0.0) + keyword_bonus
            if exp_rng is not None and exp_rng.approximate_target is not None:
                dist = abs(row.total_full_time_years - exp_rng.approximate_target)
                score += max(0.0, 0.5 - 0.15 * dist)

            uncertain_flags = [u.reason for u in profile.uncertain_items[:3]]
            explanation_parts = []
            if matched_mandatory:
                explanation_parts.append("Mandatory met: " + "; ".join(matched_mandatory))
            if matched_pref:
                explanation_parts.append("Preferred matched: " + ", ".join(matched_pref))
            if missing_pref:
                explanation_parts.append("Missing preferred: " + ", ".join(missing_pref))
            if not explanation_parts and evidence:
                explanation_parts.append(f"Matched profile & resume text ({len(evidence)} evidence item(s))")

            if soft_candidate and not passed_mandatory:
                soft_labels = list(matched_free_tokens)
                soft_expl = (
                    "Related match: " + ", ".join(soft_labels[:5])
                    if soft_labels
                    else f"Semantic relevance match ({len(evidence)} evidence item(s))"
                )
                soft_matches.append(
                    (
                        len(matched_free_tokens),
                        rag_hit_score,
                        CandidateMatchResult(
                            candidate_id=row.id,
                            resume_id=row.resume_id,
                            full_name=row.full_name,
                            total_full_time_years=row.total_full_time_years,
                            score=round(score, 4),
                            matched_mandatory=[soft_expl],
                            matched_preferred=matched_pref,
                            missing_preferred=missing_pref,
                            uncertain_flags=uncertain_flags,
                            evidence=evidence,
                            explanation=soft_expl,
                        ),
                    )
                )
                continue

            matches.append(
                CandidateMatchResult(
                    candidate_id=row.id,
                    resume_id=row.resume_id,
                    full_name=row.full_name,
                    total_full_time_years=row.total_full_time_years,
                    score=round(score, 4),
                    matched_mandatory=matched_mandatory,
                    matched_preferred=matched_pref,
                    missing_preferred=missing_pref,
                    uncertain_flags=uncertain_flags,
                    evidence=evidence,
                    explanation=" | ".join(explanation_parts),
                )
            )

        if not matches and soft_matches:
            soft_matches.sort(
                key=lambda item: (item[0], item[1], item[2].score, item[2].total_full_time_years),
                reverse=True,
            )
            return [item[2] for item in soft_matches[:limit]]

        matches.sort(key=lambda m: (m.score, m.total_full_time_years), reverse=True)
        return matches[:limit]

    def _resolve_candidate_by_ref(self, target_ref: str) -> Optional[CandidateProfileRecord]:
        row = self.db.get(CandidateProfileRecord, target_ref)
        if row is not None:
            return row
        q_low = target_ref.strip().lower()
        if not q_low:
            return None
        row = (
            self.db.execute(
                select(CandidateProfileRecord)
                .where(func.lower(CandidateProfileRecord.full_name).like(f"%{q_low}%"))
                .limit(1)
            )
            .scalars()
            .first()
        )
        if row is not None:
            return row
        best_id: Optional[str] = None
        best_ratio = 0.0
        for cand_id, cand_name in self.db.execute(
            select(CandidateProfileRecord.id, CandidateProfileRecord.full_name)
        ).all():
            name_low = (cand_name or "").strip().lower()
            if not name_low:
                continue
            r = max(
                SequenceMatcher(None, q_low, name_low).ratio(),
                *(SequenceMatcher(None, q_low, part).ratio() for part in name_low.split() if len(part) >= 3),
            )
            if r > best_ratio:
                best_ratio = r
                best_id = cand_id
        return self.db.get(CandidateProfileRecord, best_id) if (best_id and best_ratio >= 0.72) else None

    def execute_similar(self, target_ref: str, *, limit: int = 5) -> tuple[list[CandidateMatchResult], Optional[str]]:
        """Find candidates similar to a selected person using RAG semantic similarity."""
        target = self._resolve_candidate_by_ref(target_ref)
        if target is None:
            return [], f"Could not find candidate matching '{target_ref}'."

        target_profile = CandidateProfile.model_validate(json.loads(target.profile_json))
        seed_terms = [
            *(s.name for s in target_profile.skills),
            *(e.job_title or "" for e in target_profile.experience),
            *(i.value for i in target_profile.industries),
            *(p.name for p in target_profile.projects),
        ]
        seed_query = " ".join(t for t in seed_terms if t).strip() or (target.full_name or target_ref)

        page = self.retriever.search(seed_query, mode="semantic", limit=30)
        by_cand: dict[str, CandidateMatchResult] = {}
        target_skills = {s.name.lower() for s in target_profile.skills}

        for item in page.items:
            if item.candidate_id == target.id:
                continue
            if item.candidate_id not in by_cand:
                row = self.db.get(CandidateProfileRecord, item.candidate_id)
                if row is None:
                    continue
                cand_prof = CandidateProfile.model_validate(json.loads(row.profile_json))
                shared = sorted(target_skills & {s.name.lower() for s in cand_prof.skills})
                by_cand[item.candidate_id] = CandidateMatchResult(
                    candidate_id=item.candidate_id,
                    resume_id=row.resume_id,
                    full_name=item.full_name,
                    total_full_time_years=item.total_full_time_years,
                    score=round(item.semantic_score, 4),
                    matched_mandatory=[f"Similar to {target.full_name}"],
                    matched_preferred=shared,
                    evidence=[
                        EvidenceCitation(
                            quote=item.content[:220],
                            page_number=item.page_number,
                            section=item.section,
                            source="semantic_similarity",
                        )
                    ],
                    explanation=f"Semantically similar to {target.full_name}"
                    + (f" (shared skills: {', '.join(shared)})" if shared else ""),
                )

        ranked = sorted(by_cand.values(), key=lambda m: m.score, reverse=True)
        return ranked[:limit], None

    def execute_compare(self, candidate_ids: list[str]) -> list[dict]:
        """Build structured side-by-side comparison for shortlisted candidates (supports IDs or names)."""
        comparisons: list[dict] = []
        seen_ids: set[str] = set()
        for ref in candidate_ids[:5]:
            row = self._resolve_candidate_by_ref(ref)
            if row is None or row.id in seen_ids:
                continue
            seen_ids.add(row.id)
            prof = CandidateProfile.model_validate(json.loads(row.profile_json))
            comparisons.append(
                {
                    "candidate_id": row.id,
                    "full_name": row.full_name,
                    "total_full_time_years": row.total_full_time_years,
                    "demonstrated_skills": [s.name for s in prof.skills if s.competency_type == "demonstrated"],
                    "claimed_skills": [s.name for s in prof.skills if s.competency_type == "claimed"],
                    "industries": [i.value for i in prof.industries],
                    "certifications": [c.name for c in prof.certifications],
                    "leadership": [ld.scope for ld in prof.leadership_experience],
                    "cloud_platforms": [cl.platform for cl in prof.cloud_and_deployment],
                    "missing_information": prof.missing_information,
                }
            )
        return comparisons

