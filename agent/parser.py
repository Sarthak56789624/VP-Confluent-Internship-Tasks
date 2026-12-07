"""Deterministic natural-language HR query parser and follow-up specification merger."""
from __future__ import annotations

import copy
import re
from typing import Optional

from agent.spec import (
    BooleanNode,
    ExcludedCriteria,
    ExperienceRange,
    MandatoryCriteria,
    PreferredCriteria,
    SearchSpecification,
)

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

KNOWN_SKILLS = [
    "python", "pytorch", "tensorflow", "scikit-learn", "fastapi", "django", "flask",
    "react", "reactjs", "typescript", "javascript", "node", "nodejs", "java", "spring boot",
    "sql", "postgresql", "pgvector", "docker", "kubernetes", "aws", "azure", "gcp",
    "terraform", "rust", "go", "c++", "ultrasonic testing", "radiography", "asme", "autocad",
    "solidworks", "sap", "pressure vessels", "pressure equipment", "rotating equipment",
    "lifting equipment", "heat exchangers", "valves", "pumps", "eot cranes", "piping",
    "line pipes", "welding", "ndt", "expediting", "qa/qc", "vendor inspection", "surveyor",
    "mechanical engineering", "mechanical", "machine learning", "deep learning", "nlp", "llm", "rag", "langgraph",
]

KNOWN_INDUSTRIES = [
    "healthcare", "fintech", "finance", "oil & gas", "oil and gas", "e-commerce",
    "ecommerce", "retail", "manufacturing", "telecom", "edtech", "pharma", "automotive",
    "inspection", "testing", "energy", "heavy engineering",
]

KNOWN_CERTS = [
    "aws certified", "asnt level ii", "asnt level iii", "cswip", "api 510", "api 570",
    "nace", "iso 9001", "pmp", "cka", "ckad", "cissp",
]

TYPO_MAP = {
    "experinece": "experience",
    "experiance": "experience",
    "expeirence": "experience",
    "exprience": "experience",
    "experince": "experience",
    "devloper": "developer",
    "develper": "developer",
    "develepor": "developer",
    "enginer": "engineer",
    "mechnical": "mechanical",
    "survyor": "surveyor",
    "reume": "resume",
    "resme": "resume",
    "skils": "skills",
    "skil": "skill",
    "candiate": "candidate",
    "vesel": "vessel",
    "businees": "business",
    "buisness": "business",
    "anaylst": "analyst",
    "analist": "analyst",
    "proflie": "profile",
}

VAGUE_PHRASES = {
    "good", "best", "top", "great", "nice", "smart", "talented", "candidates",
    "candidate", "people", "person", "someone", "anyone", "resumes", "profiles",
    "find", "show", "get", "me", "give", "senior", "junior", "experienced", "strong",
    "folks", "help", "search", "please", "hi", "hello",
}


def _normalize_typos(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        return TYPO_MAP.get(match.group(0).lower(), match.group(0))

    return re.sub(r"\b(" + "|".join(TYPO_MAP.keys()) + r")\b", _sub, text, flags=re.IGNORECASE)


def _words_to_digits(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        return str(NUMBER_WORDS[match.group(0).lower()])

    pattern = r"\b(" + "|".join(NUMBER_WORDS.keys()) + r")\b"
    return re.sub(pattern, _sub, text, flags=re.IGNORECASE)


def _extract_experience_range(text: str) -> Optional[ExperienceRange]:
    norm = _words_to_digits(text)

    # Approximate: "approximately 7 years", "around 7 yrs", "roughly 5 years", "~7 years"
    approx = re.search(
        r"(?:approximately|approx\.?|around|roughly|about|~)\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)",
        norm,
        re.I,
    )
    if approx:
        target = float(approx.group(1))
        return ExperienceRange(approximate_target=target, approximate_tolerance=1.5)

    # Range: "5-9 years", "5–9 years", "between 5 and 9 years", or "experience between 5-10"
    rng = re.search(
        r"(?:(?:experience|exp\.?)\s+(?:between\s+)?|between\s+)(\d+(?:\.\d+)?)\s*(?:-|–|—|to|and)\s*(\d+(?:\.\d+)?)(?:\s*(?:years?|yrs?))?"
        r"|(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        norm,
        re.I,
    )
    if rng:
        lo = float(rng.group(1) or rng.group(3))
        hi = float(rng.group(2) or rng.group(4))
        if hi < lo:
            lo, hi = hi, lo
        return ExperienceRange(min_years=lo, max_years=hi)

    # Minimum: "5+ years", "at least 5 years", "minimum 5 years", "more than 5 years"
    min_m = re.search(
        r"(?:(?:at\s+least|minimum|min\.?|more\s+than|over)\s+(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*\+)\s*(?:years?|yrs?)",
        norm,
        re.I,
    )
    if min_m:
        val = float(min_m.group(1) or min_m.group(2))
        return ExperienceRange(min_years=val)

    # Maximum: "under 4 years", "less than 4 years", "up to 4 years"
    max_m = re.search(
        r"(?:under|less\s+than|up\s+to|max\.?|maximum)\s+(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        norm,
        re.I,
    )
    if max_m:
        return ExperienceRange(max_years=float(max_m.group(1)))

    # Plain "7 years experience"
    exact_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:of\s+)?experience", norm, re.I)
    if exact_m:
        val = float(exact_m.group(1))
        return ExperienceRange(min_years=val)

    return None


def _parse_boolean_expr(text: str) -> Optional[BooleanNode]:
    """Parse explicit boolean connectors (AND / OR / NOT) across known skills/terms."""
    has_explicit_logic = bool(re.search(r"\b(?:AND|OR|NOT)\b", text))
    if not has_explicit_logic:
        return None

    # Tokenize into parentheses, operators, and phrases
    raw_tokens = re.findall(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^()\s]+", text)
    # Collapse adjacent non-operator words into term phrases
    tokens: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            phrase = " ".join(buf).strip(",.;:")
            cleaned = re.sub(
                r"^(?:find|candidates|with|who|have|has|developers|engineers)\s+",
                "",
                phrase,
                flags=re.I,
            ).strip()
            if cleaned:
                tokens.append(cleaned)
            buf.clear()

    for tok in raw_tokens:
        if tok in ("(", ")", "AND", "OR", "NOT"):
            _flush()
            tokens.append(tok)
        else:
            buf.append(tok)
    _flush()

    pos = 0

    def parse_or() -> Optional[BooleanNode]:
        nonlocal pos
        left = parse_and()
        if left is None:
            return None
        children = [left]
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            right = parse_and()
            if right is not None:
                children.append(right)
        return children[0] if len(children) == 1 else BooleanNode(op="OR", children=children)

    def parse_and() -> Optional[BooleanNode]:
        nonlocal pos
        left = parse_not()
        if left is None:
            return None
        children = [left]
        while pos < len(tokens) and (tokens[pos] == "AND" or tokens[pos] == "NOT"):
            if tokens[pos] == "AND":
                pos += 1
            right = parse_not()
            if right is not None:
                children.append(right)
        return children[0] if len(children) == 1 else BooleanNode(op="AND", children=children)

    def parse_not() -> Optional[BooleanNode]:
        nonlocal pos
        if pos < len(tokens) and tokens[pos] == "NOT":
            pos += 1
            operand = parse_primary()
            if operand is not None:
                return BooleanNode(op="NOT", children=[operand])
            return None
        return parse_primary()

    def parse_primary() -> Optional[BooleanNode]:
        nonlocal pos
        if pos >= len(tokens):
            return None
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner = parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            return inner
        if tok in (")", "AND", "OR", "NOT"):
            return None
        pos += 1
        return BooleanNode(op="TERM", term=tok)

    return parse_or()


def _find_matching_terms(text_lower: str, vocabulary: list[str]) -> list[str]:
    found: list[str] = []
    for item in vocabulary:
        if re.search(rf"(?<!\w){re.escape(item)}(?!\w)", text_lower):
            found.append(item)
    return found


def parse_hr_query_deterministic(
    query: str,
    *,
    prior_spec: Optional[SearchSpecification] = None,
) -> SearchSpecification:
    """Convert natural-language HR query into validated SearchSpecification without LLM calls."""
    q = _normalize_typos(query.strip())
    q_clean = re.sub(r"'s\b", "", q, flags=re.I)
    q_lower = q_clean.lower()

    # Numeric follow-up (e.g. user replies "7" or "12" after an experience question)
    if prior_spec is not None and re.fullmatch(r"\d+(?:\.\d+)?", q):
        yrs_val = float(q)
        return merge_follow_up_spec(
            prior_spec,
            SearchSpecification(
                intent="search",
                is_follow_up=True,
                follow_up_action="refine",
                mandatory=MandatoryCriteria(experience_range=ExperienceRange(min_years=yrs_val)),
                semantic_query=f"{q} years experience",
            ),
        )

    # Detect similarity intent ("similar to <name>")
    sim_match = re.search(r"similar\s+to\s+([A-Za-z0-9 ._-]+?)(?:\s*$|\s+with\b|\s+excluding\b)", q_clean, re.I)
    if sim_match:
        target = sim_match.group(1).strip().rstrip(".")
        return SearchSpecification(
            intent="similar",
            similar_to=target,
            semantic_query=q_clean,
        )

    # Detect compare intent and extract explicit candidate names if provided ("Compare Ananya and Priya")
    has_compare_kw = bool(re.search(r"\bcompare\b", q_lower))
    if has_compare_kw and not (
        _extract_experience_range(q_clean) is not None
        or _find_matching_terms(q_lower, KNOWN_SKILLS)
        or _find_matching_terms(q_lower, KNOWN_INDUSTRIES)
        or _find_matching_terms(q_lower, KNOWN_CERTS)
        or re.search(r"\b(?:projects?|leadership|cloud)\b", q_lower)
    ):
        compare_names: list[str] = []
        comp_tail = re.sub(r"^.*?\bcompare\b", "", q_clean, flags=re.I).strip(" .")
        generic_ref = re.fullmatch(
            r"(?:(?:these|those|them|both|all|top\s*\d*|the)\b[\s,]*)*(?:candidates?|profiles?|resumes?|ones?)?",
            comp_tail,
            re.I,
        )
        if comp_tail and not generic_ref:
            for part in re.split(r"\s*(?:,|&|\band\b|\bwith\b|\bvs\.?\b)\s*", comp_tail, flags=re.I):
                cleaned_p = re.sub(r"\b(?:candidate|resume|profile|between)\b", "", part, flags=re.I).strip(" .")
                if cleaned_p and len(cleaned_p) >= 2:
                    compare_names.append(cleaned_p)
        return SearchSpecification(
            intent="compare",
            is_follow_up=prior_spec is not None,
            follow_up_action="compare",
            compare_targets=compare_names,
            semantic_query=q_clean,
        )

    # Detect follow-up refinement (add, remove, or modify conditions)
    is_remove_or_modify = bool(
        prior_spec is not None
        and re.search(
            r"\b(?:remove|drop|clear|delete|don'?t\s+require|no\s+longer\s+need|change|update|modify|switch|make\s+.+\s+preferred)\b",
            q_lower,
        )
    )
    is_follow_up = bool(
        prior_spec is not None
        and (
            is_remove_or_modify
            or re.search(r"^(?:only|also|now|add|and|but|instead|filter|exclude|without|narrow)\b", q_lower)
        )
    )

    if is_remove_or_modify and prior_spec is not None:
        merged = copy.deepcopy(prior_spec)
        merged.is_follow_up = True
        merged.follow_up_action = "refine"

        # Modify experience range (or clear it)
        if re.search(r"\b(?:remove|drop|clear)\b.*\b(?:experience|years?|yrs?)\b", q_lower):
            merged.mandatory.experience_range = None
        else:
            new_exp = _extract_experience_range(q)
            if new_exp is not None:
                merged.mandatory.experience_range = new_exp

        # Remove leadership/cloud requirements if requested
        if re.search(r"\b(?:remove|drop|don'?t\s+require|no\s+longer\s+need)\b.*\bleadership\b", q_lower):
            merged.mandatory.require_leadership = False
        if re.search(r"\b(?:remove|drop|don'?t\s+require|no\s+longer\s+need)\b.*\bcloud\b", q_lower):
            merged.mandatory.require_cloud_deployment = False

        # Move skills from mandatory -> preferred ("make X preferred")
        if re.search(r"\bmake\b.*\bpreferred\b", q_lower):
            for sk in _find_matching_terms(q_lower, KNOWN_SKILLS):
                if sk in merged.mandatory.skills:
                    merged.mandatory.skills.remove(sk)
                if sk not in merged.preferred.skills:
                    merged.preferred.skills.append(sk)

        # Remove specific skills/industries/certifications
        if re.search(r"\b(?:remove|drop|clear|don'?t\s+require|no\s+longer\s+need)\b", q_lower):
            for sk in _find_matching_terms(q_lower, KNOWN_SKILLS):
                if sk in merged.mandatory.skills:
                    merged.mandatory.skills.remove(sk)
                if sk in merged.preferred.skills:
                    merged.preferred.skills.remove(sk)
            for ind in _find_matching_terms(q_lower, KNOWN_INDUSTRIES):
                if ind in merged.mandatory.industries:
                    merged.mandatory.industries.remove(ind)
                if ind in merged.preferred.industries:
                    merged.preferred.industries.remove(ind)
            for cert in _find_matching_terms(q_lower, KNOWN_CERTS):
                if cert in merged.mandatory.certifications:
                    merged.mandatory.certifications.remove(cert)

        merged.semantic_query = f"{prior_spec.semantic_query}; {q}".strip("; ")
        return merged

    exp_range = _extract_experience_range(q)

    # Split preferred/nice-to-have clauses vs mandatory clauses
    preferred_skills: list[str] = []
    mandatory_segment = q
    missing_pref_only = bool(
        re.search(r"(?:lack|missing|without)\s+preferred", q_lower)
        or re.search(r"satisfy\s+mandatory.*?(?:lack|missing)\s+preferred", q_lower)
    )

    pref_split = re.split(r"\b(?:preferred|nice\s+to\s+have|preferably|bonus)\b[:\s]*", q, maxsplit=1, flags=re.I)
    if len(pref_split) == 2:
        mandatory_segment = pref_split[0]
        preferred_skills = _find_matching_terms(pref_split[1].lower(), KNOWN_SKILLS)

    # Handle exclusions ("without X", "not X", "exclude X", "no internships")
    excluded_skills: list[str] = []
    excluded_keywords: list[str] = []
    exclude_internships = bool(re.search(r"\b(?:no|exclude|excluding|not)\s+intern", q_lower))

    excl_match = re.findall(r"\b(?:exclude|excluding|without)\s+([A-Za-z0-9+#./\s-]+?)(?=,|\band\b|\bwith\b|$)", q, re.I)
    for chunk in excl_match:
        chunk_l = chunk.strip().lower()
        if "preferred" in chunk_l or "intern" in chunk_l:
            continue
        matched_sk = _find_matching_terms(chunk_l, KNOWN_SKILLS)
        if matched_sk:
            excluded_skills.extend(matched_sk)
        elif chunk_l:
            excluded_keywords.append(chunk_l)
        mandatory_segment = mandatory_segment.replace(chunk, "")

    mand_lower = mandatory_segment.lower()
    mandatory_skills = [s for s in _find_matching_terms(mand_lower, KNOWN_SKILLS) if s not in excluded_skills]
    mandatory_industries = _find_matching_terms(mand_lower, KNOWN_INDUSTRIES)
    mandatory_certs = _find_matching_terms(mand_lower, KNOWN_CERTS)

    require_leadership = bool(
        re.search(r"\b(?:managed?\s+teams?|team\s+lead(?:ership)?|leadership|people\s+management|supervised)\b", q_lower)
    )
    require_cloud = bool(
        re.search(r"\b(?:cloud\s+deployment|cloud\s+infrastructure|deploy(?:ed|ing)?\s+(?:on|to)\s+(?:aws|azure|gcp|cloud))\b", q_lower)
    )
    require_ai_ml_projects = bool(
        re.search(r"\b(?:ai\s+and\s+machine\s+learning\s+projects?|ml\s+projects?|strong\s+ai|machine\s+learning\s+projects?)\b", q_lower)
    )

    boolean_expr = _parse_boolean_expr(mandatory_segment)
    if boolean_expr is not None:
        # Boolean AST already represents AND/OR/NOT terms accurately
        mandatory_skills = []
    elif require_ai_ml_projects:
        mandatory_skills = [s for s in mandatory_skills if s != "machine learning"]

    # Allow broad explicit listing / summarization queries ("all candidates", "summarize resumes", "tell me about X")
    is_summary_or_all = bool(
        re.search(r"\b(?:all\s+(?:candidates|resumes|profiles)|summar(?:ize|y)|overview|tell\s+me\s+about|who\s+are)\b", q_lower)
    )

    # Ambiguity check when query has no concrete filters or searchable domain terms
    words = [w for w in re.findall(r"[a-zA-Z0-9+#.]{2,}", q_lower) if w not in VAGUE_PHRASES and not w.isdigit()]
    has_concrete_signal = any([
        mandatory_skills,
        preferred_skills,
        mandatory_industries,
        mandatory_certs,
        exp_range is not None,
        require_leadership,
        require_cloud,
        require_ai_ml_projects,
        boolean_expr is not None,
        missing_pref_only,
        excluded_skills,
        excluded_keywords,
        is_follow_up,
        is_summary_or_all,
        len(words) >= 1,
    ])

    if not has_concrete_signal:
        return SearchSpecification(
            intent="clarify",
            needs_clarification=True,
            ambiguity_reasons=["Query lacks specific role, skill, industry, or experience criteria."],
            clarification_questions=[
                "Which role or primary technical skills are mandatory (e.g., Python, React, Mechanical QA/QC)?",
                "What years-of-experience range or industry background do you require?",
                "Are there any nice-to-have (preferred) skills or exclusions?",
            ],
            semantic_query=q,
        )

    spec = SearchSpecification(
        intent="search",
        is_follow_up=is_follow_up,
        follow_up_action="refine" if is_follow_up else "replace",
        mandatory=MandatoryCriteria(
            skills=mandatory_skills,
            boolean_expr=boolean_expr,
            industries=mandatory_industries,
            certifications=mandatory_certs,
            experience_range=exp_range,
            require_leadership=require_leadership,
            require_cloud_deployment=require_cloud,
            require_strong_ai_ml_projects=require_ai_ml_projects,
            semantic_topics=[q],
        ),
        preferred=PreferredCriteria(skills=preferred_skills),
        excluded=ExcludedCriteria(
            skills=excluded_skills,
            keywords=excluded_keywords,
            exclude_internships=exclude_internships,
        ),
        missing_preferred_only=missing_pref_only,
        semantic_query=q,
    )

    if is_follow_up and prior_spec is not None:
        return merge_follow_up_spec(prior_spec, spec)
    return spec


def merge_follow_up_spec(
    prior: SearchSpecification,
    delta: SearchSpecification,
) -> SearchSpecification:
    """Preserve prior search constraints and apply follow-up refinements cleanly."""
    merged = copy.deepcopy(prior)
    merged.intent = delta.intent
    merged.is_follow_up = True
    merged.follow_up_action = "refine"

    for sk in delta.mandatory.skills:
        if sk not in merged.mandatory.skills:
            merged.mandatory.skills.append(sk)
    for ind in delta.mandatory.industries:
        if ind not in merged.mandatory.industries:
            merged.mandatory.industries.append(ind)
    for cert in delta.mandatory.certifications:
        if cert not in merged.mandatory.certifications:
            merged.mandatory.certifications.append(cert)

    if delta.mandatory.experience_range is not None:
        merged.mandatory.experience_range = delta.mandatory.experience_range
    if delta.mandatory.boolean_expr is not None:
        merged.mandatory.boolean_expr = delta.mandatory.boolean_expr
    if delta.mandatory.require_leadership:
        merged.mandatory.require_leadership = True
    if delta.mandatory.require_cloud_deployment:
        merged.mandatory.require_cloud_deployment = True
    if delta.mandatory.require_strong_ai_ml_projects:
        merged.mandatory.require_strong_ai_ml_projects = True

    for sk in delta.preferred.skills:
        if sk not in merged.preferred.skills:
            merged.preferred.skills.append(sk)
    for sk in delta.excluded.skills:
        if sk not in merged.excluded.skills:
            merged.excluded.skills.append(sk)
        if sk in merged.mandatory.skills:
            merged.mandatory.skills.remove(sk)
    for kw in delta.excluded.keywords:
        if kw not in merged.excluded.keywords:
            merged.excluded.keywords.append(kw)
    if delta.excluded.exclude_internships:
        merged.excluded.exclude_internships = True
    if delta.missing_preferred_only:
        merged.missing_preferred_only = True

    merged.semantic_query = f"{prior.semantic_query}; {delta.semantic_query}".strip("; ")
    return merged

