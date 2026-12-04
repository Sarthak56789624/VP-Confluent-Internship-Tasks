"""Reusable prompts for converting HR instructions to SearchSpecification and evidence explanations."""
from __future__ import annotations

import json
from typing import Optional

from agent.spec import SearchSpecification


def build_query_understanding_prompt(
    query: str,
    *,
    prior_spec: Optional[SearchSpecification] = None,
    prior_candidates: Optional[list[dict]] = None,
    validation_feedback: Optional[str] = None,
) -> str:
    """Build reusable prompt converting natural-language HR queries into SearchSpecification JSON."""
    context_block = ""
    if prior_spec is not None or prior_candidates:
        prior_summary = prior_spec.model_dump(mode="json") if prior_spec else {}
        cand_summary = prior_candidates or []
        context_block = f"""
CONVERSATION CONTEXT (use this if the user's message is a follow-up refinement, comparison, or similarity query):
Prior SearchSpecification: {json.dumps(prior_summary, ensure_ascii=False)}
Prior Shown Candidates: {json.dumps(cand_summary, ensure_ascii=False)}
"""

    feedback_block = (
        f"\nPREVIOUS OUTPUT FAILED VALIDATION:\n{validation_feedback}\nFix and output valid JSON only.\n"
        if validation_feedback
        else ""
    )

    return f"""You are an HR query understanding engine. Convert the recruiter's natural-language instruction into a validated SearchSpecification JSON object.
NEVER generate SQL. Output JSON only.

RULES:
1. Distinguish conditions strictly:
   - "mandatory": required skills, industries, certifications, experience_range, leadership, cloud deployment, AI/ML projects.
   - "preferred": nice-to-have / preferred skills or traits.
   - "optional": bonus keywords.
   - "excluded": NOT conditions, excluded skills, excluded titles, or exclude_internships.
2. Support AND, OR, NOT via "mandatory.boolean_expr" using nodes:
   - {{"op": "AND"|"OR", "children": [...]}}
   - {{"op": "NOT", "children": [child]}}
   - {{"op": "TERM", "term": "Python"}}
3. Numerical ranges & approximate experience:
   - "5-9 years" -> {{"min_years": 5.0, "max_years": 9.0}}
   - "approximately seven years" -> {{"approximate_target": 7.0, "approximate_tolerance": 1.5}}
4. Special intents:
   - "similar to <person>" -> intent="similar", similar_to="<person>"
   - "compare ..." -> intent="compare", compare_targets=[...]
   - "satisfy mandatory requirements but lack preferred skills" -> missing_preferred_only=true
5. Ambiguity:
   - If the request is too vague to search meaningfully (e.g. "find good people", "best candidates", "senior folks" with no role/skill/domain and no prior search context), set intent="clarify", needs_clarification=true, and provide 2-3 helpful clarification_questions.
{context_block}{feedback_block}
Recruiter Instruction: {query}

Reply with JSON matching SearchSpecification:
{{
  "intent": "search"|"compare"|"similar"|"clarify"|"explain",
  "is_follow_up": bool,
  "follow_up_action": "replace"|"refine"|"compare"|"similar_to_result"|"explain",
  "mandatory": {{
    "skills": [str],
    "boolean_expr": object|null,
    "industries": [str],
    "certifications": [str],
    "experience_range": {{"min_years": float|null, "max_years": float|null, "approximate_target": float|null, "approximate_tolerance": float}}|null,
    "require_leadership": bool,
    "require_cloud_deployment": bool,
    "require_strong_ai_ml_projects": bool,
    "semantic_topics": [str]
  }},
  "preferred": {{"skills": [str], "industries": [str], "certifications": [str], "semantic_topics": [str]}},
  "optional": [str],
  "excluded": {{"skills": [str], "industries": [str], "job_titles": [str], "keywords": [str], "exclude_internships": bool}},
  "missing_preferred_only": bool,
  "similar_to": str|null,
  "compare_targets": [str],
  "semantic_query": str,
  "needs_clarification": bool,
  "clarification_questions": [str],
  "ambiguity_reasons": [str]
}}"""


def build_evidence_explanation_prompt(query: str, candidate_evidence: list[dict]) -> str:
    """Build prompt summarizing grounded resume evidence without inventing facts."""
    return f"""Summarize why each candidate matches or partially matches the HR requirement.
Use ONLY the provided candidate facts and retrieved resume evidence quotes/pages. Never invent facts.
Requirement: {query}
Candidates Evidence: {json.dumps(candidate_evidence, ensure_ascii=False)}
Reply with JSON only: {{"explanations": [{{"candidate_id": str, "summary": str}}]}}"""

