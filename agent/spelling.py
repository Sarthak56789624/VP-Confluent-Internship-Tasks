"""Dynamic, corpus-aware spelling correction and related-word resolution for HR search."""
from __future__ import annotations

from difflib import SequenceMatcher
import re
import threading
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent.parser import KNOWN_CERTS, KNOWN_INDUSTRIES, KNOWN_SKILLS, TYPO_MAP, VAGUE_PHRASES
from database.models import (
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    ConversationRecord,
    ResumeChunkRecord,
)

# Common recruitment vocabulary supplemented with live DB corpus tokens
DOMAIN_ROLE_WORDS = {
    "developer", "developers", "engineer", "engineers", "engineering",
    "analyst", "analysts", "analytics", "analysis",
    "manager", "managers", "management", "architect", "architects", "architecture",
    "consultant", "consultants", "designer", "designers", "design",
    "scientist", "scientists", "specialist", "specialists",
    "coordinator", "coordinators", "executive", "executives",
    "associate", "associates", "director", "directors", "supervisor", "supervisors",
    "inspector", "inspectors", "inspection", "surveyor", "surveyors",
    "technician", "technicians", "auditor", "auditors", "recruiter", "recruiters",
    "researcher", "researchers", "administrator", "administrators",
    "experience", "experienced", "leadership", "cloud", "deployment",
    "backend", "frontend", "fullstack", "devops", "software", "hardware",
    "mechanical", "electrical", "civil", "chemical", "industrial", "clinical",
    "business", "finance", "financial", "banking", "accounting",
    "product", "project", "projects", "operations", "marketing", "sales",
    "quality", "assurance", "testing", "automation", "database", "databases",
    "security", "network", "networks", "infrastructure", "support", "service",
    "artificial", "intelligence", "machine", "learning", "deep", "science",
    "certification", "certifications", "certified", "degree", "bachelor", "master",
    "mumbai", "pune", "bengaluru", "bangalore", "hyderabad", "chennai", "delhi",
    "noida", "gurgaon", "kolkata", "ahmedabad", "remote",
}

# Conversational filler words & operators that should not be rewritten or treated as typo targets
SKIP_TOKENS = (
    set(VAGUE_PHRASES)
    | {
        "and", "or", "not", "the", "for", "with", "without", "exclude", "excluding",
        "from", "into", "onto", "upon", "about", "around", "approx", "approximately",
        "roughly", "nearly", "between", "under", "over", "less", "more", "than",
        "at", "in", "on", "of", "to", "by", "as", "is", "am", "are", "was", "were",
        "be", "been", "being", "do", "does", "did", "can", "could", "would", "should",
        "will", "may", "might", "must", "shall", "have", "has", "had", "having",
        "who", "whom", "whose", "which", "what", "where", "when", "how", "why",
        "this", "that", "these", "those", "here", "there", "they", "them", "their",
        "you", "your", "our", "his", "her", "its", "any", "all", "both", "each",
        "only", "also", "now", "add", "new", "keep", "make", "change", "update",
        "modify", "switch", "remove", "drop", "clear", "delete", "filter", "narrow",
        "instead", "similar", "compare", "lack", "missing", "satisfy", "mandatory",
        "preferred", "nice", "bonus", "preferably", "require", "required", "requires",
        "requirement", "requirements", "need", "want", "looking", "provide", "send",
        "share", "fetch", "bring", "check", "open", "view", "display", "select",
        "pick", "recommend", "suggest", "tell", "explain", "summarize", "summary",
        "overview", "report", "generate", "create", "export", "prepare", "list",
        "match", "matching", "suitable", "appropriate", "related", "word", "words",
        "spelling", "mistake", "error", "role", "roles", "job", "jobs", "position",
        "positions", "work", "worked", "working", "years", "year", "yrs", "yr",
        "months", "month", "full", "time", "intern", "internship", "internships",
        "team", "teams", "managed", "manage", "supervised", "yes", "no", "confirm",
        "approve", "proceed", "ahead", "go", "pls", "plz", "kindly", "hey", "hello",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "twenty",
        "don't", "doesn't", "didn't", "won't", "can't", "isn't", "aren't", "wasn't",
        "resume", "resumes", "cv", "cvs", "profile", "profiles", "detail", "details",
        "info", "information", "file", "files", "pdf", "pdfs", "document", "documents",
        "name", "named", "called", "already", "previous", "prior", "still", "yet",
        "minimum", "min", "maximum", "max", "least", "most", "very", "such", "some",
    }
)

MONTH_WORDS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}


class SpellingSuggestion(BaseModel):
    original: str
    corrected: str
    related_words: list[str] = Field(default_factory=list)


class SpellResolutionResult(BaseModel):
    original_query: str
    corrected_query: str
    suggestions: list[SpellingSuggestion] = Field(default_factory=list)
    related_map: dict[str, list[str]] = Field(default_factory=dict)


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(ch in it for ch in short)


_VOCAB_LOCK = threading.Lock()
_VOCAB_CACHE: dict[tuple[str, int, int], tuple[set[str], set[str], set[str], list[str]]] = {}


def _collect_vocabulary(db: Optional[Session]) -> tuple[set[str], set[str], set[str], list[str]]:
    """Return (core_words, db_words, all_target_words, db_phrases), cached by DB + row counts."""
    cache_key: Optional[tuple[str, int, int]] = None
    if db is not None:
        db_url = str(db.bind.url) if db.bind is not None else "mem"
        cand_count = int(db.scalar(select(func.count()).select_from(CandidateProfileRecord)) or 0)
        chunk_count = int(db.scalar(select(func.count()).select_from(ResumeChunkRecord)) or 0)
        cache_key = (db_url, cand_count, chunk_count)
        with _VOCAB_LOCK:
            cached = _VOCAB_CACHE.get(cache_key)
            if cached is not None:
                return cached

    core_words: set[str] = set()
    for term in [*KNOWN_SKILLS, *KNOWN_INDUSTRIES, *KNOWN_CERTS]:
        for tok in re.findall(r"[a-z]{3,}", term.lower()):
            core_words.add(tok)

    db_words: set[str] = set()
    db_phrases: list[str] = []
    seen_phrases: set[str] = set()

    def _add_phrase(val: Optional[str], *, is_core: bool = False) -> None:
        if not val:
            return
        cleaned = re.sub(r"\s+", " ", val.strip())
        if not cleaned:
            return
        low = cleaned.lower()
        if low not in seen_phrases and 3 <= len(low) <= 60:
            seen_phrases.add(low)
            db_phrases.append(cleaned)
        for tok in re.findall(r"[a-z]{3,}", low):
            if tok not in SKIP_TOKENS and tok not in MONTH_WORDS:
                db_words.add(tok)
                if is_core:
                    core_words.add(tok)

    if db is not None:
        for full_name, location in db.execute(
            select(CandidateProfileRecord.full_name, CandidateProfileRecord.location)
        ).all():
            _add_phrase(full_name, is_core=True)
            _add_phrase(location)

        for cert_name, cert_norm in db.execute(
            select(CandidateCertificationRecord.name, CandidateCertificationRecord.normalized_name)
        ).all():
            _add_phrase(cert_name, is_core=True)
            _add_phrase(cert_norm, is_core=True)

        for skill_name, skill_norm in db.execute(
            select(CandidateSkillRecord.skill_name, CandidateSkillRecord.normalized_name)
        ).all():
            _add_phrase(skill_name, is_core=True)
            _add_phrase(skill_norm, is_core=True)

        for job_title, industry, company in db.execute(
            select(
                CandidateExperienceRecord.job_title,
                CandidateExperienceRecord.industry,
                CandidateExperienceRecord.company,
            )
        ).all():
            _add_phrase(job_title, is_core=True)
            _add_phrase(industry)
            _add_phrase(company)

        for proj_name, in db.execute(select(CandidateProjectRecord.name)).all():
            _add_phrase(proj_name)

        offset = 0
        while offset < 5000:
            chunk_batch = (
                db.execute(select(ResumeChunkRecord.content).offset(offset).limit(500))
                .scalars()
                .all()
            )
            if not chunk_batch:
                break
            for ch_text in chunk_batch:
                for tok in re.findall(r"[a-z]{3,}", (ch_text or "").lower()):
                    if tok not in SKIP_TOKENS and tok not in MONTH_WORDS:
                        db_words.add(tok)
            if len(chunk_batch) < 500:
                break
            offset += len(chunk_batch)

    all_targets = (DOMAIN_ROLE_WORDS | core_words | db_words) - MONTH_WORDS
    result = (core_words, db_words, all_targets, db_phrases)
    if cache_key is not None:
        with _VOCAB_LOCK:
            if len(_VOCAB_CACHE) >= 8:
                _VOCAB_CACHE.clear()
            _VOCAB_CACHE[cache_key] = result
    return result


def _is_exact_vocab_match(token_low: str, exact_pool: set[str]) -> bool:
    if token_low in exact_pool:
        return True
    if len(token_low) >= 4:
        if token_low.endswith("s") and token_low[:-1] in exact_pool:
            return True
        if token_low.endswith("es") and token_low[:-2] in exact_pool:
            return True
        if f"{token_low}s" in exact_pool:
            return True
    return False


def _score_candidate_word(token: str, cand: str, *, in_db: bool, in_core: bool) -> float:
    len_diff = abs(len(cand) - len(token))
    if len_diff > 3:
        return 0.0
    ratio = SequenceMatcher(None, token, cand).ratio()
    bonus = 0.0
    if token[0] == cand[0]:
        bonus += 0.04
    if len(token) >= 4 and len(cand) > len(token) and _is_subsequence(token, cand):
        bonus += 0.06
    if in_db:
        bonus += 0.05
    elif in_core:
        bonus += 0.02
    return ratio + bonus


def _find_related_words_for_typo(
    token_low: str,
    *,
    core_words: set[str],
    db_words: set[str],
    all_targets: set[str],
    db_phrases: list[str],
) -> tuple[Optional[str], list[str]]:
    """Find best spelling correction and related resume/domain words for a single misspelled token."""
    typo_direct = TYPO_MAP.get(token_low)

    # Search candidate words using length-appropriate minimum SequenceMatcher ratios
    scored: list[tuple[float, str]] = []
    min_raw_ratio = 0.78 if len(token_low) == 4 else (0.85 if len(token_low) == 3 else 0.72)
    pool = core_words if len(token_low) <= 3 else (all_targets - SKIP_TOKENS)

    for cand in pool:
        if cand == token_low or abs(len(cand) - len(token_low)) > 3:
            continue
        if len(token_low) <= 3 and len(cand) > 4:
            continue
        raw_ratio = SequenceMatcher(None, token_low, cand).ratio()
        if raw_ratio < min_raw_ratio:
            continue
        total_score = _score_candidate_word(
            token_low,
            cand,
            in_db=(cand in db_words),
            in_core=(cand in core_words),
        )
        scored.append((total_score, cand))

    # Compound / missing-space check (e.g. "powerbi" -> "power bi", "scikitlearn" -> "scikit-learn")
    compound_hit: Optional[str] = None
    if len(token_low) >= 6:
        for phrase in [*KNOWN_SKILLS, *KNOWN_INDUSTRIES, *KNOWN_CERTS, *db_phrases]:
            compact = re.sub(r"[^a-z0-9]", "", phrase.lower())
            if compact == token_low or (
                abs(len(compact) - len(token_low)) <= 1
                and SequenceMatcher(None, token_low, compact).ratio() >= 0.88
            ):
                if " " in phrase or "-" in phrase:
                    compound_hit = phrase.lower()
                    break

    if compound_hit and not typo_direct:
        related = [compound_hit]
        for _, w in sorted(scored, reverse=True):
            if w not in related and len(related) < 5:
                related.append(w)
        return compound_hit, related

    if not scored and not typo_direct:
        return None, []

    scored.sort(key=lambda pair: (-pair[0], len(pair[1]), pair[1]))
    best_word = typo_direct or scored[0][1]

    related: list[str] = [best_word]
    for sc, w in scored:
        if w not in related and (sc >= 0.78 or w.startswith(best_word[:4])):
            related.append(w)
        if len(related) >= 4:
            break

    # Include stems / morphological siblings from DB (e.g. analyst -> analytics, analysis)
    stem = best_word[:5] if len(best_word) >= 6 else (best_word[:4] if len(best_word) >= 5 else "")
    if stem:
        for w in sorted(db_words | DOMAIN_ROLE_WORDS):
            if w not in related and w.startswith(stem) and abs(len(w) - len(best_word)) <= 5:
                related.append(w)
            if len(related) >= 5:
                break

    # Include a matching DB phrase context if available (e.g. "business analyst")
    for ph in db_phrases:
        ph_low = ph.lower()
        if re.search(rf"(?<!\w){re.escape(best_word)}(?!\w)", ph_low) and ph_low not in related and len(related) < 5:
            if len(ph_low.split()) <= 3:
                related.append(ph_low)

    return best_word, related[:5]


def resolve_query_spelling(query: str, *, db: Optional[Session] = None) -> SpellResolutionResult:
    """Detect spelling mistakes in an HR query and map each to its best correction and related words."""
    raw = query.strip()
    if not raw:
        return SpellResolutionResult(original_query=query, corrected_query=query)

    core_words, db_words, all_targets, db_phrases = _collect_vocabulary(db)
    exact_pool = all_targets | SKIP_TOKENS | MONTH_WORDS

    suggestions: list[SpellingSuggestion] = []
    seen_originals: set[str] = set()
    related_map: dict[str, list[str]] = {}
    out_parts: list[str] = []
    last_idx = 0

    for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", raw):
        token = m.group(0)
        start, end = m.span()
        out_parts.append(raw[last_idx:start])
        last_idx = end

        # Preserve explicit uppercase boolean operators untouched
        if token in {"AND", "OR", "NOT"}:
            out_parts.append(token)
            continue

        possessive = ""
        base = token
        if token.lower().endswith("'s") and len(token) >= 5 and token.lower() not in SKIP_TOKENS:
            base = token[:-2]
            possessive = token[-2:]

        base_low = base.lower()
        if "'" in base or len(base_low) < 3:
            out_parts.append(token)
            continue

        # Skip valid stopwords / months unless explicitly in TYPO_MAP
        if base_low not in TYPO_MAP and (base_low in SKIP_TOKENS or base_low in MONTH_WORDS):
            out_parts.append(token)
            continue

        # Skip words already matching DB or domain vocabulary
        if base_low not in TYPO_MAP and _is_exact_vocab_match(base_low, exact_pool):
            out_parts.append(token)
            continue

        corrected, related = _find_related_words_for_typo(
            base_low,
            core_words=core_words,
            db_words=db_words,
            all_targets=all_targets,
            db_phrases=db_phrases,
        )
        if not corrected:
            out_parts.append(token)
            continue

        out_parts.append(f"{corrected}{possessive}")
        if base_low not in seen_originals:
            seen_originals.add(base_low)
            suggestions.append(
                SpellingSuggestion(
                    original=base,
                    corrected=corrected,
                    related_words=related,
                )
            )
        existing_rel = related_map.setdefault(corrected, [])
        for rw in related:
            if rw not in existing_rel:
                existing_rel.append(rw)

    out_parts.append(raw[last_idx:])
    corrected_query = "".join(out_parts)

    return SpellResolutionResult(
        original_query=raw,
        corrected_query=corrected_query,
        suggestions=suggestions,
        related_map=related_map,
    )


def format_spelling_banner(suggestions: list[SpellingSuggestion]) -> str:
    """Format a concise human-readable note showing detected spelling corrections and related words."""
    if not suggestions:
        return ""
    parts: list[str] = []
    for item in suggestions:
        rel_list = [w for w in item.related_words if w]
        if rel_list:
            parts.append(f'"{item.original}" → {item.corrected} (related: {", ".join(rel_list)})')
        else:
            parts.append(f'"{item.original}" → {item.corrected}')
    return "Detected spelling related words: " + "; ".join(parts)


class AutocompleteSuggestion(BaseModel):
    text: str
    label: str
    category: str  # candidate | skill | role | industry | certification | history | spelling | keyword
    subtitle: Optional[str] = None


_AUTOCOMPLETE_CACHE: dict[tuple[str, int, int], list[tuple[str, str, str, int]]] = {}


def _get_autocomplete_entries(db: Optional[Session]) -> list[tuple[str, str, str, int]]:
    """Build and cache categorized (display_text, lower_text, category, priority) suggestions."""
    cache_key: Optional[tuple[str, int, int]] = None
    if db is not None:
        db_url = str(db.bind.url) if db.bind is not None else "mem"
        cand_count = int(db.scalar(select(func.count()).select_from(CandidateProfileRecord)) or 0)
        chunk_count = int(db.scalar(select(func.count()).select_from(ResumeChunkRecord)) or 0)
        cache_key = (db_url, cand_count, chunk_count)
        with _VOCAB_LOCK:
            cached = _AUTOCOMPLETE_CACHE.get(cache_key)
            if cached is not None:
                return cached

    entries_by_low: dict[str, tuple[str, str, str, int]] = {}

    def _add(display: Optional[str], category: str, priority: int) -> None:
        if not display:
            return
        cleaned = re.sub(r"\s+", " ", display.strip())
        if len(cleaned) < 2 or len(cleaned) > 70:
            return
        low = cleaned.lower()
        existing = entries_by_low.get(low)
        if existing is None or priority > existing[3]:
            entries_by_low[low] = (cleaned, low, category, priority)

    if db is not None:
        for full_name, location in db.execute(
            select(CandidateProfileRecord.full_name, CandidateProfileRecord.location)
        ).all():
            _add(full_name, "candidate", 100)
            _add(location, "keyword", 55)

        for skill_name, in db.execute(select(CandidateSkillRecord.skill_name)).all():
            _add(skill_name, "skill", 95)

        for job_title, industry in db.execute(
            select(CandidateExperienceRecord.job_title, CandidateExperienceRecord.industry)
        ).all():
            _add(job_title, "role", 90)
            _add(industry, "industry", 80)

        for cert_name, in db.execute(select(CandidateCertificationRecord.name)).all():
            _add(cert_name, "certification", 82)

        for proj_name, in db.execute(select(CandidateProjectRecord.name)).all():
            if proj_name and len(proj_name.split()) <= 5:
                _add(proj_name, "keyword", 60)

    for s in KNOWN_SKILLS:
        _add(s.title() if len(s) > 3 else s.upper(), "skill", 70)
    for ind in KNOWN_INDUSTRIES:
        _add(ind.title(), "industry", 65)
    for cert in KNOWN_CERTS:
        _add(cert.upper() if len(cert) <= 6 else cert.title(), "certification", 62)
    for role in sorted(DOMAIN_ROLE_WORDS):
        _add(role, "role", 50)

    entries = list(entries_by_low.values())
    if cache_key is not None:
        with _VOCAB_LOCK:
            if len(_AUTOCOMPLETE_CACHE) >= 8:
                _AUTOCOMPLETE_CACHE.clear()
            _AUTOCOMPLETE_CACHE[cache_key] = entries
    return entries


def suggest_autocomplete(
    query: str,
    *,
    db: Optional[Session] = None,
    limit: int = 8,
) -> list[AutocompleteSuggestion]:
    """Return instant Google-style search suggestions for partial or misspelled HR queries."""
    max_items = max(1, min(limit, 15))
    raw = query or ""
    q_stripped = re.sub(r"\s+", " ", raw.strip())
    q_low = q_stripped.lower()
    entries = _get_autocomplete_entries(db)

    history_entries: list[tuple[str, str, str, int]] = []
    if db is not None:
        recent_titles = (
            db.execute(
                select(ConversationRecord.title)
                .order_by(ConversationRecord.updated_at.desc())
                .limit(12)
            )
            .scalars()
            .all()
        )
        for t in recent_titles:
            if t and 3 <= len(t.strip()) <= 80:
                clean_t = t.strip()
                history_entries.append((clean_t, clean_t.lower(), "history", 85))

    pool = history_entries + entries

    if not q_low:
        # Starter suggestions on focus: recent queries + top candidates, skills & roles
        seen_empty: set[str] = set()
        starters: list[AutocompleteSuggestion] = []
        for disp, low, cat, _prio in sorted(pool, key=lambda e: (-e[3], len(e[0]), e[1])):
            if low in seen_empty or cat == "keyword":
                continue
            seen_empty.add(low)
            starters.append(AutocompleteSuggestion(text=disp, label=disp, category=cat))
            if len(starters) >= max_items:
                break
        return starters

    scored: dict[str, tuple[float, AutocompleteSuggestion]] = {}

    def _push(text: str, label: str, category: str, score: float, subtitle: Optional[str] = None) -> None:
        key = text.strip().lower()
        if not key:
            return
        cur = scored.get(key)
        if cur is None or score > cur[0]:
            scored[key] = (
                score,
                AutocompleteSuggestion(text=text.strip(), label=label.strip(), category=category, subtitle=subtitle),
            )

    # 1. Direct phrase prefix and word-boundary matches against full query
    for disp, low, cat, prio in pool:
        if low == q_low:
            _push(disp, disp, cat, 300.0 + prio)
        elif low.startswith(q_low):
            _push(disp, disp, cat, 220.0 + prio - 0.1 * len(low))
        elif re.search(rf"(?<!\w){re.escape(q_low)}", low):
            _push(disp, disp, cat, 160.0 + prio - 0.1 * len(low))

    # 2. Trailing-word completion & live spelling correction for multi-word queries
    trailing_space = raw.endswith(" ")
    tokens = q_stripped.split(" ") if q_stripped else []
    tail = "" if trailing_space else (tokens[-1].lower() if tokens else "")
    head = q_stripped if trailing_space else " ".join(tokens[:-1]).strip()

    if len(tokens) >= 1 and tail and len(tail) >= 2:
        for disp, low, cat, prio in entries:
            if head:
                if low.startswith(tail):
                    full_text = f"{head} {disp}"
                    _push(full_text, disp, cat, 190.0 + prio - 0.1 * len(low))
                elif " " not in low and len(tail) >= 3:
                    typo_target = TYPO_MAP.get(tail)
                    ratio = SequenceMatcher(None, tail, low).ratio()
                    if typo_target == low or (ratio >= 0.72 and abs(len(low) - len(tail)) <= 3):
                        full_text = f"{head} {disp}"
                        _push(
                            full_text,
                            disp,
                            "spelling",
                            175.0 + ratio * 40.0 + prio * 0.2,
                            subtitle=f'Did you mean "{disp}"?',
                        )
            elif len(tail) >= 3 and " " not in low:
                typo_target = TYPO_MAP.get(tail)
                ratio = SequenceMatcher(None, tail, low).ratio()
                if typo_target == low or (
                    not low.startswith(tail) and ratio >= 0.72 and abs(len(low) - len(tail)) <= 3
                ):
                    _push(
                        disp,
                        disp,
                        "spelling",
                        150.0 + ratio * 40.0 + prio * 0.2,
                        subtitle=f'Related to "{tail}"',
                    )

        # Also check DB corpus words (e.g. if user misspelled a resume word not in skill list)
        if len(scored) < max_items and db is not None and len(tail) >= 3:
            core_w, db_w, all_w, db_ph = _collect_vocabulary(db)
            corr, rel_list = _find_related_words_for_typo(
                tail, core_words=core_w, db_words=db_w, all_targets=all_w, db_phrases=db_ph
            )
            for idx, rw in enumerate([corr, *rel_list] if corr else rel_list):
                if not rw:
                    continue
                cand_text = f"{head} {rw}" if head else rw
                _push(
                    cand_text,
                    rw,
                    "spelling",
                    145.0 - idx * 3.0,
                    subtitle=f'Spelling match for "{tail}"',
                )
    elif trailing_space and head:
        # Helpful next-word completions after space (e.g. "python " -> "python developer", "python in healthcare")
        for disp, _low, cat, prio in entries:
            if cat in ("role", "skill", "industry") and prio >= 65 and disp.lower() not in head.lower():
                _push(f"{head} {disp}", disp, cat, 120.0 + prio)

    ranked = sorted(scored.values(), key=lambda pair: (-pair[0], len(pair[1].text), pair[1].text.lower()))
    return [item for _, item in ranked[:max_items]]
