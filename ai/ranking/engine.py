"""Evidence-based candidate ranking and comparison engine."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.executor import (
    _candidate_search_corpus,
    _contains_term,
    _contains_term_or_related,
    evaluate_boolean_node,
)
from agent.parser import parse_hr_query_deterministic
from agent.spec import SearchSpecification
from agent.spelling import resolve_query_spelling
from ai.embeddings.base import EmbeddingProvider
from ai.extraction.schema import CandidateProfile
from ai.rag.retriever import RAGRetriever
from ai.ranking.models import (
    PROTECTED_CHARACTERISTICS,
    CandidateComparisonResult,
    CandidateFeatureVector,
    RankedCandidate,
    RankingResponse,
    RankingWeights,
    ScoreComponent,
)
from ai.ranking.scorers import BaseCandidateRanker, WeightedLinearRanker
from database.models import CandidateProfileRecord, HumanReviewRecord, ResumeChunkRecord


def strip_protected_attributes(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure protected characteristics are never passed into ranking features."""
    return {k: v for k, v in data.items() if k.strip().lower() not in PROTECTED_CHARACTERISTICS}


class CandidateRankingEngine:
    """Computes non-discriminatory, evidence-backed candidate rankings and comparisons."""

    def __init__(
        self,
        db: Session,
        embedding_provider: EmbeddingProvider,
        *,
        ranker: Optional[BaseCandidateRanker] = None,
    ) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.retriever = RAGRetriever(db, embedding_provider)
        self.ranker = ranker or WeightedLinearRanker()

    def _compute_experience_score(
        self,
        years: float,
        spec: SearchSpecification,
    ) -> tuple[float, str]:
        rng = spec.mandatory.experience_range
        if rng is None:
            # Neutral positive scaling when no explicit range is requested (saturates at 10 yrs)
            score = min(1.0, years / 10.0) if years > 0 else 0.0
            return round(score, 4), f"{years} yrs full-time experience."

        if rng.approximate_target is not None:
            tol = max(0.5, rng.approximate_tolerance)
            dist = abs(years - rng.approximate_target)
            score = max(0.0, 1.0 - (dist / (tol * 2.0)))
            return round(score, 4), f"{years} yrs vs target ~{rng.approximate_target} yrs."

        if rng.min_years is not None and rng.max_years is not None:
            if rng.min_years <= years <= rng.max_years:
                mid = (rng.min_years + rng.max_years) / 2.0
                span = max(0.5, (rng.max_years - rng.min_years) / 2.0)
                score = 0.8 + 0.2 * max(0.0, 1.0 - abs(years - mid) / span)
                return round(score, 4), f"{years} yrs within {rng.min_years}-{rng.max_years} yrs range."
            dist = min(abs(years - rng.min_years), abs(years - rng.max_years))
            return round(max(0.0, 0.4 - 0.15 * dist), 4), f"{years} yrs outside {rng.min_years}-{rng.max_years} yrs."

        if rng.min_years is not None:
            if years >= rng.min_years:
                bonus = min(0.25, (years - rng.min_years) * 0.05)
                return round(min(1.0, 0.75 + bonus), 4), f"{years} yrs meets >= {rng.min_years} yrs."
            ratio = years / max(0.5, rng.min_years)
            return round(max(0.0, 0.45 * ratio), 4), f"{years} yrs below >= {rng.min_years} yrs."

        if rng.max_years is not None:
            if years <= rng.max_years:
                return 1.0, f"{years} yrs within <= {rng.max_years} yrs."
            return 0.2, f"{years} yrs exceeds <= {rng.max_years} yrs."

        return 0.5, f"{years} yrs experience."

    def _extract_features(
        self,
        row: CandidateProfileRecord,
        spec: SearchSpecification,
        weights: RankingWeights,
        semantic_scores_by_cand: dict[str, float],
        semantic_cites_by_cand: dict[str, list[dict[str, Any]]],
        chunk_texts: Optional[list[str]] = None,
    ) -> CandidateFeatureVector:
        # Ignore any protected attributes in extensions when computing features
        profile = CandidateProfile.model_validate(json.loads(row.profile_json))
        profile.extensions = strip_protected_attributes(profile.extensions)

        if chunk_texts is None:
            chunk_rows = (
                self.db.execute(
                    select(ResumeChunkRecord)
                    .where(ResumeChunkRecord.candidate_id == row.id)
                    .order_by(ResumeChunkRecord.chunk_index)
                    .limit(20)
                )
                .scalars()
                .all()
            )
            chunk_texts = [c.content for c in chunk_rows]
        corpus = _candidate_search_corpus(profile, chunk_texts)

        # 1. Mandatory check (must be evaluated before preference ranking)
        failed_mandatory: list[str] = []
        exp_rng = spec.mandatory.experience_range
        if exp_rng is not None:
            if exp_rng.min_years is not None and row.total_full_time_years < exp_rng.min_years:
                failed_mandatory.append(
                    f"Experience {row.total_full_time_years} yrs < minimum {exp_rng.min_years} yrs"
                )
            if exp_rng.max_years is not None and row.total_full_time_years > exp_rng.max_years:
                failed_mandatory.append(
                    f"Experience {row.total_full_time_years} yrs > maximum {exp_rng.max_years} yrs"
                )

        if spec.mandatory.boolean_expr is not None:
            if not evaluate_boolean_node(spec.mandatory.boolean_expr, corpus):
                failed_mandatory.append("Did not satisfy mandatory boolean condition")

        for req_sk in spec.mandatory.skills:
            if not _contains_term_or_related(corpus, req_sk, spec.related_terms)[0]:
                failed_mandatory.append(f"Missing mandatory skill: {req_sk}")

        for req_ind in spec.mandatory.industries:
            if not _contains_term_or_related(corpus, req_ind, spec.related_terms)[0]:
                failed_mandatory.append(f"Missing mandatory industry: {req_ind}")

        for req_cert in spec.mandatory.certifications:
            if not _contains_term_or_related(corpus, req_cert, spec.related_terms)[0]:
                failed_mandatory.append(f"Missing mandatory certification: {req_cert}")

        if spec.excluded.exclude_internships and row.total_full_time_months == 0 and any(
            e.is_internship for e in profile.experience
        ):
            failed_mandatory.append("Excluded: internship-only experience")

        for ex_sk in spec.excluded.skills:
            if _contains_term(corpus, ex_sk):
                failed_mandatory.append(f"Excluded skill present: {ex_sk}")

        for ex_kw in spec.excluded.keywords:
            if _contains_term(corpus, ex_kw):
                failed_mandatory.append(f"Excluded keyword present: {ex_kw}")

        mandatory_met = len(failed_mandatory) == 0

        # 2. Skills scoring (demonstrated vs claimed distinction)
        target_skills = list(dict.fromkeys([*spec.mandatory.skills, *spec.preferred.skills, *spec.optional]))
        skill_lookup = {s.name.strip().lower(): s for s in profile.skills}
        demo_matched: list[str] = []
        claimed_matched: list[str] = []
        missing_skills: list[str] = []
        evidence_items: list[dict[str, Any]] = []

        if target_skills:
            skill_points = 0.0
            for sk_name in target_skills:
                sk_l = sk_name.strip().lower()
                entry = skill_lookup.get(sk_l)
                if entry is not None:
                    if entry.competency_type == "demonstrated":
                        demo_matched.append(sk_name)
                        skill_points += weights.demonstrated_skill_multiplier
                    else:
                        claimed_matched.append(sk_name)
                        skill_points += weights.claimed_skill_multiplier
                    for ev in entry.evidence[:1]:
                        evidence_items.append(
                            {"quote": ev.quote, "page_number": ev.page_number, "section": "skills", "source": entry.competency_type}
                        )
                elif _contains_term(corpus, sk_l):
                    claimed_matched.append(sk_name)
                    skill_points += weights.claimed_skill_multiplier
                else:
                    missing_skills.append(sk_name)
            max_pts = len(target_skills) * weights.demonstrated_skill_multiplier
            skills_score = min(1.0, skill_points / max_pts) if max_pts > 0 else 0.0
            skills_reason = (
                f"Demonstrated: {demo_matched or ['none']}; "
                f"Claimed only: {claimed_matched or ['none']}; "
                f"Missing: {missing_skills or ['none']}."
            )
        else:
            demo_count = sum(1 for s in profile.skills if s.competency_type == "demonstrated")
            claimed_count = sum(1 for s in profile.skills if s.competency_type == "claimed")
            demo_matched = [s.name for s in profile.skills if s.competency_type == "demonstrated"]
            claimed_matched = [s.name for s in profile.skills if s.competency_type == "claimed"]
            weighted_cnt = demo_count * weights.demonstrated_skill_multiplier + claimed_count * weights.claimed_skill_multiplier
            skills_score = min(1.0, weighted_cnt / 5.0)
            skills_reason = f"{demo_count} demonstrated and {claimed_count} claimed skill(s)."

        # 3. Experience score
        exp_score, exp_reason = self._compute_experience_score(row.total_full_time_years, spec)

        # 4. Projects score
        query_tokens = [
            t for t in re.findall(r"[a-zA-Z0-9+#.]{2,}", spec.semantic_query.lower())
            if t not in {"find", "candidates", "with", "years", "experience", "and", "the", "for"}
        ]
        if profile.projects:
            relevant_projs = 0
            for proj in profile.projects:
                p_blob = " ".join([proj.name, proj.description or "", *proj.technologies, *proj.outcomes]).lower()
                if not query_tokens or any(_contains_term(p_blob, tok) for tok in query_tokens):
                    relevant_projs += 1
                    ev = proj.evidence[0] if proj.evidence else None
                    evidence_items.append(
                        {
                            "quote": ev.quote if ev else proj.name,
                            "page_number": ev.page_number if ev else None,
                            "section": "projects",
                            "source": "project",
                        }
                    )
            projects_score = min(1.0, (0.5 + 0.25 * relevant_projs) if relevant_projs > 0 else 0.25)
            projects_reason = f"{relevant_projs}/{len(profile.projects)} project(s) align with query."
        else:
            projects_score = 0.0
            projects_reason = "No extracted projects."

        # 5. Domain / industry score
        target_industries = list(dict.fromkeys([*spec.mandatory.industries, *spec.preferred.industries]))
        cand_industries = [i.value for i in profile.industries]
        if target_industries:
            matched_inds = [ind for ind in target_industries if _contains_term(corpus, ind)]
            domain_score = len(matched_inds) / len(target_industries)
            domain_reason = f"Matched domain(s): {matched_inds or ['none']}."
        elif cand_industries:
            domain_score = 0.5
            domain_reason = f"Listed domain(s): {', '.join(cand_industries)}."
        else:
            domain_score = 0.0
            domain_reason = "No industry domain explicitly identified."

        # 6. Certifications score
        target_certs = list(dict.fromkeys([*spec.mandatory.certifications, *spec.preferred.certifications]))
        if target_certs:
            matched_certs = [c for c in target_certs if _contains_term(corpus, c)]
            cert_score = len(matched_certs) / len(target_certs)
            cert_reason = f"Matched certification(s): {matched_certs or ['none']}."
        elif profile.certifications:
            cert_score = min(1.0, len(profile.certifications) * 0.5)
            cert_reason = f"{len(profile.certifications)} certification(s): {', '.join(c.name for c in profile.certifications)}."
        else:
            cert_score = 0.0
            cert_reason = "No certifications listed."

        # 7. Semantic similarity score
        sem_score = round(max(0.0, min(1.0, semantic_scores_by_cand.get(row.id, 0.0))), 4)
        sem_reason = f"Semantic similarity={sem_score:.3f}."
        if row.id in semantic_cites_by_cand:
            evidence_items.extend(semantic_cites_by_cand[row.id][:2])

        return CandidateFeatureVector(
            candidate_id=row.id,
            full_name=row.full_name,
            mandatory_met=mandatory_met,
            failed_mandatory_reasons=failed_mandatory,
            skills_score=round(skills_score, 4),
            experience_score=round(exp_score, 4),
            projects_score=round(projects_score, 4),
            domain_score=round(domain_score, 4),
            certifications_score=round(cert_score, 4),
            semantic_score=sem_score,
            total_full_time_years=row.total_full_time_years,
            demonstrated_skills_matched=demo_matched,
            claimed_skills_matched=claimed_matched,
            missing_skills=missing_skills,
            missing_information=profile.missing_information,
            uncertain_items=[u.reason for u in profile.uncertain_items],
            evidence=evidence_items[:6],
            component_reasons={
                "skills": skills_reason,
                "experience": exp_reason,
                "projects": projects_reason,
                "domain": domain_reason,
                "certifications": cert_reason,
                "semantic_similarity": sem_reason,
            },
        )

    def _build_breakdown(self, feat: CandidateFeatureVector, weights: RankingWeights) -> list[ScoreComponent]:
        norm = weights.normalized()
        raw_map = {
            "skills": feat.skills_score,
            "experience": feat.experience_score,
            "projects": feat.projects_score,
            "domain": feat.domain_score,
            "certifications": feat.certifications_score,
            "semantic_similarity": feat.semantic_score,
        }
        return [
            ScoreComponent(
                criterion=criterion,
                weight_applied=round(norm[criterion], 4),
                raw_score=round(raw_val, 4),
                weighted_points=round(norm[criterion] * raw_val * 100.0, 2),
                reason=feat.component_reasons.get(criterion, ""),
            )
            for criterion, raw_val in raw_map.items()
        ]

    def rank(
        self,
        query: str,
        *,
        spec: Optional[SearchSpecification] = None,
        weights: Optional[RankingWeights] = None,
        include_unmet_for_review: bool = True,
        include_comparison: bool = False,
        limit: int = 20,
    ) -> RankingResponse:
        """Rank candidates with mandatory gating first, weighted scoring, and full explanations."""
        spell_res = resolve_query_spelling(query, db=self.db)
        effective_query = spell_res.corrected_query or query
        if spec is None:
            active_spec = parse_hr_query_deterministic(effective_query)
            if spell_res.related_map:
                active_spec.related_terms = spell_res.related_map
        else:
            active_spec = spec
        active_weights = weights or RankingWeights()

        sem_page = (
            self.retriever.search(active_spec.semantic_query or effective_query, mode="semantic", limit=100)
            if (active_spec.semantic_query or effective_query).strip()
            else None
        )
        sem_scores: dict[str, float] = {}
        sem_cites: dict[str, list[dict[str, Any]]] = {}
        if sem_page is not None:
            for item in sem_page.items:
                sem_scores[item.candidate_id] = max(sem_scores.get(item.candidate_id, 0.0), item.semantic_score)
                sem_cites.setdefault(item.candidate_id, []).append(
                    {
                        "quote": item.content[:220],
                        "page_number": item.page_number,
                        "section": item.section,
                        "source": "semantic_chunk",
                    }
                )

        # Fetch human review statuses cleanly
        review_rows = self.db.execute(select(HumanReviewRecord)).scalars().all()
        latest_review = {r.candidate_id: r.decision for r in review_rows}

        # Stream candidate rows in bounded batches
        features: list[CandidateFeatureVector] = []
        offset = 0
        batch_size = 100
        while True:
            rows = (
                self.db.execute(
                    select(CandidateProfileRecord).order_by(CandidateProfileRecord.id).offset(offset).limit(batch_size)
                )
                .scalars()
                .all()
            )
            if not rows:
                break
            cand_ids = [r.id for r in rows]
            chunk_rows = (
                self.db.execute(
                    select(ResumeChunkRecord.candidate_id, ResumeChunkRecord.content)
                    .where(ResumeChunkRecord.candidate_id.in_(cand_ids))
                    .order_by(ResumeChunkRecord.candidate_id, ResumeChunkRecord.chunk_index)
                )
                .all()
            )
            chunks_by_cand: dict[str, list[str]] = {}
            for cid, content in chunk_rows:
                lst = chunks_by_cand.setdefault(cid, [])
                if len(lst) < 20:
                    lst.append(content)
            for row in rows:
                features.append(
                    self._extract_features(
                        row,
                        active_spec,
                        active_weights,
                        sem_scores,
                        sem_cites,
                        chunk_texts=chunks_by_cand.get(row.id, []),
                    )
                )
            if len(rows) < batch_size:
                break
            offset += len(rows)

        raw_indices = self.ranker.score_candidates(features, active_weights)

        recommended: list[RankedCandidate] = []
        needs_clarification: list[RankedCandidate] = []

        for feat, rel_idx in zip(features, raw_indices):
            breakdown = self._build_breakdown(feat, active_weights)
            bucket = "recommended_for_review" if feat.mandatory_met else "needs_human_clarification"
            explanation_parts = [
                f"Alignment index {rel_idx}/100.",
                *(f"{c.criterion}: {c.reason}" for c in breakdown if c.raw_score > 0),
            ]
            if feat.failed_mandatory_reasons:
                explanation_parts.append("Unmet mandatory: " + "; ".join(feat.failed_mandatory_reasons))
            if feat.uncertain_items:
                explanation_parts.append("Uncertain items flagged for HR review.")

            cand_obj = RankedCandidate(
                rank=0,
                candidate_id=feat.candidate_id,
                full_name=feat.full_name,
                mandatory_met=feat.mandatory_met,
                failed_mandatory_reasons=feat.failed_mandatory_reasons,
                review_bucket=bucket,
                relevance_index=rel_idx,
                total_full_time_years=feat.total_full_time_years,
                demonstrated_skills_matched=feat.demonstrated_skills_matched,
                claimed_skills_matched=feat.claimed_skills_matched,
                missing_skills=feat.missing_skills,
                missing_information=feat.missing_information,
                uncertain_items=feat.uncertain_items,
                score_breakdown=breakdown,
                evidence=feat.evidence,
                explanation=" ".join(explanation_parts),
                human_review_status=latest_review.get(feat.candidate_id, "pending_review"),
            )
            if feat.mandatory_met:
                recommended.append(cand_obj)
            elif include_unmet_for_review:
                needs_clarification.append(cand_obj)

        recommended.sort(key=lambda c: (c.relevance_index, c.total_full_time_years), reverse=True)
        needs_clarification.sort(key=lambda c: (c.relevance_index, c.total_full_time_years), reverse=True)

        recommended = recommended[:limit]
        for idx, item in enumerate(recommended, start=1):
            item.rank = idx
        for idx, item in enumerate(needs_clarification, start=1):
            item.rank = idx

        comparison = self.compare(recommended[:5]) if include_comparison and recommended else None

        return RankingResponse(
            query=query,
            weights_used=active_weights,
            recommended_for_review=recommended,
            needs_human_clarification=needs_clarification,
            comparison=comparison,
        )

    @staticmethod
    def compare(candidates: list[RankedCandidate]) -> CandidateComparisonResult:
        """Build candidate-to-candidate comparison identifying leaders per criterion."""
        if not candidates:
            return CandidateComparisonResult(summary="No candidates to compare.")

        criteria = ["skills", "experience", "projects", "domain", "certifications", "semantic_similarity"]
        leaders: dict[str, Optional[str]] = {}
        for crit in criteria:
            best_name = None
            best_val = -1.0
            for c in candidates:
                comp = next((sc for sc in c.score_breakdown if sc.criterion == crit), None)
                if comp and comp.raw_score > best_val:
                    best_val = comp.raw_score
                    best_name = c.full_name or c.candidate_id
            leaders[crit] = best_name if best_val > 0 else None

        top_name = candidates[0].full_name or candidates[0].candidate_id
        return CandidateComparisonResult(
            candidates=candidates,
            leaders_by_criterion=leaders,
            summary=(
                f"Compared {len(candidates)} candidate(s) for HR review; "
                f"highest overall alignment index: {top_name} ({candidates[0].relevance_index}/100)."
            ),
        )

