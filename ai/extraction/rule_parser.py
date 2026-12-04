"""Rich multi-domain deterministic resume parser for CPU/offline fallback extraction."""
from __future__ import annotations

import re
from typing import Any, Optional

# Curated multi-domain competency vocabulary (Software, Cloud, Data/AI, Mechanical, QA/QC, Oil & Gas, Electrical, Civil)
SKILL_CATALOG: list[tuple[str, str]] = [
    ("Python", "programming"),
    ("Java", "programming"),
    ("TypeScript", "programming"),
    ("JavaScript", "programming"),
    ("C++", "programming"),
    ("Go", "programming"),
    ("Rust", "programming"),
    ("SQL", "database"),
    ("PostgreSQL", "database"),
    ("pgvector", "database"),
    ("FastAPI", "backend"),
    ("Django", "backend"),
    ("Flask", "backend"),
    ("Spring Boot", "backend"),
    ("Node.js", "backend"),
    ("React", "frontend"),
    ("PyTorch", "ai_ml"),
    ("TensorFlow", "ai_ml"),
    ("Scikit-learn", "ai_ml"),
    ("Machine Learning", "ai_ml"),
    ("Deep Learning", "ai_ml"),
    ("NLP", "ai_ml"),
    ("LLM", "ai_ml"),
    ("RAG", "ai_ml"),
    ("LangGraph", "ai_ml"),
    ("AWS", "cloud"),
    ("Azure", "cloud"),
    ("GCP", "cloud"),
    ("Kubernetes", "devops"),
    ("Docker", "devops"),
    ("Terraform", "devops"),
    ("Pressure Vessels", "mechanical_inspection"),
    ("Pressure Equipment", "mechanical_inspection"),
    ("Rotating Equipment", "mechanical_inspection"),
    ("Lifting Equipment", "mechanical_inspection"),
    ("Heat Exchangers", "mechanical_inspection"),
    ("Pumps", "mechanical_inspection"),
    ("Valves", "mechanical_inspection"),
    ("Control / Safety Valves", "mechanical_inspection"),
    ("EOT Cranes", "mechanical_inspection"),
    ("Line Pipes", "piping"),
    ("Piping", "piping"),
    ("Welding", "fabrication"),
    ("Fabricated Items", "fabrication"),
    ("NDT", "inspection"),
    ("Ultrasonic Testing", "inspection"),
    ("Radiography", "inspection"),
    ("Magnetic Particle Testing", "inspection"),
    ("Liquid Penetrant Testing", "inspection"),
    ("Expediting", "supply_chain"),
    ("Supplier Technical Assessment", "qa_qc"),
    ("Vendor Inspection", "qa_qc"),
    ("QA/QC", "qa_qc"),
    ("Quality Assurance", "qa_qc"),
    ("Quality Control", "qa_qc"),
    ("Surveyor", "inspection"),
    ("Carbon Steel", "materials"),
    ("Duplex Steel", "materials"),
    ("Stainless Steel", "materials"),
    ("ASME", "codes_standards"),
    ("API", "codes_standards"),
    ("ISO 9001", "codes_standards"),
    ("AutoCAD", "cad"),
    ("SolidWorks", "cad"),
    ("ANSYS", "cad"),
    ("SAP", "erp"),
    ("MS Excel", "tools"),
]

INDUSTRY_CATALOG: list[tuple[str, list[str]]] = [
    ("Inspection / Testing / Certification (TIC)", ["bureau veritas", "surveyor", "third party inspection", "tpi", "expediting", "supplier technical assessment"]),
    ("Oil & Gas / Energy", ["oil & gas", "oil and gas", "refinery", "petrochemical", "offshore", "pressure vessels", "line pipes", "piping"]),
    ("Manufacturing / Heavy Engineering", ["manufacturing", "fabricated items", "rotating equipment", "heat exchangers", "eot cranes", "mechanical engineering"]),
    ("Healthcare", ["healthcare", "clinical", "hospital", "medical", "fhir", "radiology", "pharma"]),
    ("FinTech / Finance", ["fintech", "banking", "billing", "payments", "finance", "trading"]),
    ("Cloud / SaaS / AI", ["saas", "cloud", "microservices", "rag", "kubernetes", "aws", "azure"]),
]

CERT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bASNT\s+(?:SNT-TC-1A\s+)?Level\s+(?:I{1,3}|[123])(?:\s+(?:in\s+)?[A-Za-z,&/\s]{1,30})?", re.I),
    re.compile(r"\bCSWIP\s*[\d.]+", re.I),
    re.compile(r"\bAPI\s*(?:510|570|653|580|936|1169)\b", re.I),
    re.compile(r"\bNACE\s+(?:CIP\s*)?Level\s*[123]\b", re.I),
    re.compile(r"\bAWS\s+Certified\s+[A-Za-z0-9 \-–]{3,45}", re.I),
    re.compile(r"\b(?:ISO\s*9001(?::\d{4})?\s*(?:Lead\s+Auditor)?|PMP|CKA|CKAD|CISSP)\b", re.I),
]

# Case-sensitive abbreviations avoid matching lowercase English words ("be", "me", "ba", "ms")
DEGREE_PATTERN = re.compile(
    r"\b("
    r"B\.?\s?Tech\.?|M\.?\s?Tech\.?|B\.?\s?Sc\.?|M\.?\s?Sc\.?|M\.?\s?B\.?\s?A\.?|Ph\.?\s?D\.?"
    r"|B\.E\.|BE(?=\s*[\(\-,:]|\s+in\b)|M\.E\.|ME(?=\s*[\(\-,:]|\s+in\b)"
    r"|M\.S\.|B\.A\.|Bachelor(?:'s)?\s+of\s+[A-Za-z &]+|Master(?:'s)?\s+of\s+[A-Za-z &]+"
    r"|[Dd]iploma\s+in\s+[A-Za-z &]+"
    r")\s*(?:\(([^)\n]{2,60})\)|\bin\s+([A-Za-z &]{3,50}))?"
)

DATE_RANGE_PATTERN = re.compile(
    r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{4}|\d{4})\s*(?:-|–|—|to)\s*(Present|Current|Now|Till\s*Date|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{4}|\d{4})",
    re.I,
)

DATE_LIKE_DIGITS = re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$|^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")


def _extract_valid_phone(text: str) -> Optional[str]:
    # Prefer labeled phone/mobile first
    labeled = re.search(
        r"(?im)(?:phone|mobile|mob|tel|contact(?:\s+no)?)\s*[:\-]?\s*(\+?\d[\d\s\-()]{7,18}\d)",
        text,
    )
    if labeled:
        cand = labeled.group(1).strip()
        if not DATE_LIKE_DIGITS.match(cand) and len(re.sub(r"\D", "", cand)) >= 9:
            return cand

    for m in re.finditer(r"(?<!\d)(\+?\d[\d\s\-()]{8,17}\d)(?!\d)", text):
        cand = m.group(1).strip()
        if DATE_LIKE_DIGITS.match(cand):
            continue
        digits = re.sub(r"\D", "", cand)
        # Skip likely dates/passports/IDs (real phones have >= 10 digits or explicit + country code)
        if cand.startswith("+") and 9 <= len(digits) <= 15:
            return cand
        if len(digits) in (10, 11, 12) and not re.search(r"(?:19|20)\d{2}", cand):
            return cand
    return None


def _split_pages(text: str) -> list[tuple[int, str]]:
    chunks = re.split(r"(?:^|\n)\[Page\s+(\d+)\]\n", text)
    if len(chunks) <= 1:
        return [(1, text.strip())]
    pages: list[tuple[int, str]] = []
    idx = 1
    while idx + 1 < len(chunks):
        try:
            pnum = int(chunks[idx])
        except ValueError:
            pnum = len(pages) + 1
        pages.append((pnum, chunks[idx + 1].strip()))
        idx += 2
    return pages or [(1, text.strip())]


def _find_page_for_quote(pages: list[tuple[int, str]], quote: str) -> int:
    q = quote.strip().lower()
    if q:
        for pnum, content in pages:
            if q in content.lower():
                return pnum
    return pages[0][0] if pages else 1


def parse_resume_structured_fallback(text: str) -> dict[str, Any]:
    """Deterministically parse rich candidate fields from multi-domain resumes with verbatim evidence."""
    pages = _split_pages(text)
    full_text = "\n\n".join(content for _, content in pages)

    # 1. Contact details
    name = None
    name_labeled = re.search(r"(?im)^(?:full\s+)?name\s*[:\-]\s*(.+)$", full_text)
    if name_labeled:
        cand_name = name_labeled.group(1).strip()
        # Handle inline labeled fields on same line (e.g. "SUSHIL SAHANI Date of Birth : ...")
        cand_name = re.split(
            r"\s+(?:Date\s+of\s+Birth|DOB|Passport|Location|Present\s+Position|Email|Phone|Mobile)\s*[:\-]",
            cand_name,
            maxsplit=1,
            flags=re.I,
        )[0].strip()
        if cand_name:
            name = cand_name
    if not name:
        name_inline = re.search(
            r"(?i)\bName\s*:\s*([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,4})",
            full_text,
        )
        if name_inline:
            name = re.split(
                r"\s+(?:Date|DOB|Passport|Location|Present)\b",
                name_inline.group(1).strip(),
                maxsplit=1,
                flags=re.I,
            )[0].strip()
    if not name:
        first_line = next(
            (ln.strip() for ln in full_text.splitlines() if ln.strip() and not ln.strip().startswith("[Page ")),
            None,
        )
        if first_line and len(first_line.split()) <= 5 and "@" not in first_line and ":" not in first_line:
            name = first_line

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", full_text)
    phone = _extract_valid_phone(full_text)
    links = re.findall(r"https?://[^\s,)>]+", full_text)

    location = None
    loc_m = re.search(
        r"(?i)\b(?:Location|City|Address|Base\s+Location)\s*[:\-]\s*([A-Za-z0-9 ,.\-/]{2,60}?)(?=\s+(?:Total\s+Experience|Experience|Educational|Email|Phone|Mobile|DOB|Present)\b|\n|$)",
        full_text,
    )
    if loc_m:
        location = loc_m.group(1).strip(" ,.-")

    contact_ev = [{"quote": name, "page_number": _find_page_for_quote(pages, name)}] if name else []

    # 2. Experience extraction (dated intervals + titled position lines)
    experience_entries: list[dict[str, Any]] = []
    seen_exp_keys: set[tuple[str, str]] = set()
    all_lines = full_text.splitlines()

    for idx_line, line in enumerate(all_lines):
        ln = line.strip()
        if len(ln) < 8 or re.search(r"\b(?:education|university|college|b\.?tech|b\.?e\.?|m\.?sc|diploma|certified|dob|birth|passport|issue\s+or\s+update|valid\s+till)\b", ln, re.I):
            continue
        rng_m = DATE_RANGE_PATTERN.search(ln)
        if rng_m:
            s_raw, e_raw = rng_m.group(1).strip(), rng_m.group(2).strip()
            is_cur = bool(re.match(r"^(?:present|current|now|till\s*date)$", e_raw, re.I))
            is_intern = bool(re.search(r"\b(?:intern|internship|trainee|apprentice)\b", ln, re.I))
            head = DATE_RANGE_PATTERN.sub("", ln).strip(" -–—|():,")
            head = re.sub(r"(?i)^(?:duration|period|dates?|tenure|from|employment\s+period)\s*[:\-–]*\s*", "", head).strip(" -–—|():,")
            title, company = head or None, None
            if not title:
                # Look back up to 2 lines for company/designation headers above a "Duration:" line
                prev_lines = [all_lines[j].strip() for j in range(max(0, idx_line - 2), idx_line) if all_lines[j].strip()]
                if len(prev_lines) >= 2:
                    company, title = prev_lines[-2][:80], prev_lines[-1][:80]
                elif len(prev_lines) == 1:
                    title = prev_lines[0][:80]
            elif " - " in head:
                parts = [p.strip() for p in head.split(" - ", 1)]
                title, company = parts[0] or None, parts[1] or None
            elif " at " in head.lower():
                parts = re.split(r"\s+at\s+", head, maxsplit=1, flags=re.I)
                title, company = parts[0].strip() or None, parts[1].strip() or None
            if title and title.lower() in ("duration", "period", "dates", "date", "tenure"):
                title = None
            key = ((title or "").lower(), s_raw.lower())
            if key not in seen_exp_keys:
                seen_exp_keys.add(key)
                experience_entries.append(
                    {
                        "company": company,
                        "job_title": title,
                        "start_date_raw": s_raw,
                        "end_date_raw": e_raw,
                        "is_current": is_cur,
                        "is_internship": is_intern,
                        "responsibilities": [ln] if len(ln) > 20 else [],
                        "tools_used": [],
                        "missing_dates": False,
                        "evidence": [{"quote": ln[:220], "page_number": _find_page_for_quote(pages, ln)}],
                    }
                )

    # Extract present position & organization labels (common in surveyor / corporate CV templates)
    pos_m = re.search(
        r"(?i)\b(?:Present\s+Position|Current\s+Role|Designation)\s*[:\-]\s*([A-Za-z0-9 /&.\-]{2,60}?)(?=\s+(?:Location|Total|Experience|Company|Email)\b|\n|$)",
        full_text,
    )
    org_since_m = re.search(
        r"(?i)\bExperience\s+in\s+([A-Za-z0-9 .&\-]{2,35}?)\s*[:\-]\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4})",
        full_text,
    )
    if pos_m and not experience_entries:
        pos_title = pos_m.group(1).strip()
        company_name = org_since_m.group(1).strip() if org_since_m else None
        start_str = org_since_m.group(2).strip() if org_since_m else None
        quote = pos_m.group(0).strip()
        experience_entries.append(
            {
                "company": company_name,
                "job_title": pos_title,
                "start_date_raw": start_str,
                "end_date_raw": "Present" if start_str else None,
                "is_current": True,
                "is_internship": False,
                "responsibilities": [],
                "tools_used": [],
                "missing_dates": start_str is None,
                "evidence": [{"quote": quote, "page_number": _find_page_for_quote(pages, quote)}],
            }
        )

    # Check explicit stated "Total Experience : 7 Years" for transparency notes & tenure fallback
    stated_years_m = re.search(
        r"(?i)\bTotal\s+(?:Work\s+)?Experience\s*[:\-]\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:Years?|Yrs?)",
        full_text,
    )

    # 3. Skills, tools & classification (demonstrated vs claimed)
    skills: list[dict[str, Any]] = []
    tools_and_technologies: list[dict[str, Any]] = []
    exp_blob = " ".join(
        (e.get("job_title") or "") + " " + " ".join(e.get("responsibilities", []))
        for e in experience_entries
    ).lower()
    # Also consider narrative Work Experience / Responsibilities / Projects lines as work context
    work_context_lines = [
        ln.strip()
        for ln in full_text.splitlines()
        if any(
            kw in ln.lower()
            for kw in ("experience", "responsibilit", "project", "built", "designed", "performed", "inspected", "deployed", "managed", "led", "surveyor")
        )
    ]
    work_corpus = exp_blob + " " + " ".join(work_context_lines).lower()

    seen_skills: set[str] = set()
    for skill_name, category in SKILL_CATALOG:
        pat = re.compile(rf"(?<!\w){re.escape(skill_name)}(?!\w)", re.I)
        m = pat.search(full_text)
        if m:
            norm = skill_name.lower()
            if norm in seen_skills:
                continue
            seen_skills.add(norm)
            matched_quote = m.group(0)
            pnum = _find_page_for_quote(pages, matched_quote)
            is_demo = bool(pat.search(work_corpus))
            skills.append(
                {
                    "name": skill_name,
                    "category": category,
                    "competency_type": "demonstrated" if is_demo else "claimed",
                    "evidence": [{"quote": matched_quote, "page_number": pnum}],
                }
            )
            tools_and_technologies.append(
                {
                    "value": skill_name,
                    "evidence": [{"quote": matched_quote, "page_number": pnum}],
                }
            )

    # Attach matched demonstrated skills onto primary experience entry so cross-validation sees them
    if experience_entries:
        experience_entries[0]["tools_used"] = [
            s["name"] for s in skills if s["competency_type"] == "demonstrated"
        ][:20]

    # 4. Education
    education: list[dict[str, Any]] = []
    seen_edu: set[str] = set()
    for line in full_text.splitlines():
        if re.search(r"\b(?:passport|birth|experience)\b", line, re.I) and not re.search(r"\b(?:Educational\s+Qualification|Education|Degree|University|College|Institute)\b", line, re.I):
            continue
        for dm in DEGREE_PATTERN.finditer(line):
            deg = dm.group(1).strip()
            field = (dm.group(2) or dm.group(3) or "").strip() or None
            if len(deg) < 2:
                continue
            yr_m = re.search(r"\b(19\d{2}|20\d{2})\b", line)
            key = f"{deg.lower()}|{(field or '').lower()}"
            if key in seen_edu:
                continue
            seen_edu.add(key)
            quote = dm.group(0).strip()
            education.append(
                {
                    "degree": deg,
                    "field_of_study": field,
                    "institution": None,
                    "graduation_year": yr_m.group(1) if yr_m else None,
                    "grade": None,
                    "evidence": [{"quote": quote, "page_number": _find_page_for_quote(pages, quote)}],
                }
            )

    # 5. Certifications
    certifications: list[dict[str, Any]] = []
    seen_certs: set[str] = set()
    for pat in CERT_PATTERNS:
        for cm in pat.finditer(full_text):
            cname = cm.group(0).strip()
            if cname.lower() not in seen_certs:
                seen_certs.add(cname.lower())
                certifications.append(
                    {
                        "name": cname,
                        "issuer": None,
                        "year": None,
                        "credential_id": None,
                        "evidence": [{"quote": cname, "page_number": _find_page_for_quote(pages, cname)}],
                    }
                )

    # 6. Industries
    industries: list[dict[str, Any]] = []
    full_lower = full_text.lower()
    for ind_name, triggers in INDUSTRY_CATALOG:
        hit_kw = next((t for t in triggers if t in full_lower), None)
        if hit_kw:
            industries.append(
                {
                    "value": ind_name,
                    "evidence": [{"quote": hit_kw, "page_number": _find_page_for_quote(pages, hit_kw)}],
                }
            )

    # 7. Projects
    projects: list[dict[str, Any]] = []
    in_projects = False
    for line in full_text.splitlines():
        s = line.strip()
        if re.match(r"^(?:PROJECTS?|KEY\s+PROJECTS?)\s*[:\-]?\s*$", s, re.I):
            in_projects = True
            continue
        if in_projects:
            if not s or re.match(r"^(?:EDUCATION|CERTIFICATIONS?|SKILLS|EXPERIENCE|ACHIEVEMENTS)\b", s, re.I):
                in_projects = False
                continue
            proj_name = s.split(" - ", 1)[0].strip("•*- ")[:100]
            if len(proj_name) >= 4:
                projects.append(
                    {
                        "name": proj_name,
                        "role": None,
                        "description": s[:280],
                        "technologies": [],
                        "outcomes": [],
                        "evidence": [{"quote": s[:200], "page_number": _find_page_for_quote(pages, s[:80])}],
                    }
                )

    # 8. Leadership & Cloud
    leadership: list[dict[str, Any]] = []
    lead_m = re.search(r"(?i)\b((?:led|managed|supervised|mentored)\s+(?:a\s+)?team\s+of\s+(\d+)[^\n.;]{0,80})", full_text)
    if lead_m:
        leadership.append(
            {
                "role": "Team Lead / Manager",
                "scope": lead_m.group(1).strip(),
                "team_size": int(lead_m.group(2)),
                "evidence": [{"quote": lead_m.group(1).strip(), "page_number": _find_page_for_quote(pages, lead_m.group(1))}],
            }
        )

    cloud_entries: list[dict[str, Any]] = []
    cloud_tools = [s["name"] for s in skills if s["category"] in ("cloud", "devops")]
    if cloud_tools:
        cloud_entries.append(
            {
                "platform": cloud_tools[0],
                "services_and_tools": cloud_tools,
                "description": f"Cloud/DevOps tools referenced: {', '.join(cloud_tools)}",
                "evidence": [{"quote": cloud_tools[0], "page_number": _find_page_for_quote(pages, cloud_tools[0])}],
            }
        )

    uncertain_items: list[dict[str, Any]] = [
        {
            "field_path": "extraction",
            "reason": "Extracted via local multi-domain rule engine (enable Cloud LLM or Ollama in AI Configuration for full semantic LLM parsing).",
            "page_number": 1,
        }
    ]
    achievements: list[dict[str, Any]] = []
    exp_summary_override: dict[str, Any] = {}
    if stated_years_m:
        yrs = float(stated_years_m.group(1))
        quote_yrs = stated_years_m.group(0).strip()
        achievements.append(
            {
                "value": f"Resume states {quote_yrs}",
                "evidence": [{"quote": quote_yrs, "page_number": _find_page_for_quote(pages, quote_yrs)}],
            }
        )
        exp_summary_override = {
            "total_full_time_months": int(round(yrs * 12)),
            "total_full_time_years": round(yrs, 2),
        }
        uncertain_items.append(
            {
                "field_path": "experience_summary",
                "reason": f"Using explicitly stated '{quote_yrs}' because individual job end/start dates were incomplete.",
                "raw_value": quote_yrs,
                "page_number": _find_page_for_quote(pages, quote_yrs),
            }
        )

    payload: dict[str, Any] = {
        "contact": {
            "full_name": name,
            "email": email_match.group(0) if email_match else None,
            "phone": phone,
            "location": location,
            "links": links,
            "evidence": contact_ev,
        },
        "skills": skills,
        "experience": experience_entries,
        "education": education,
        "certifications": certifications,
        "projects": projects,
        "industries": industries,
        "tools_and_technologies": tools_and_technologies,
        "leadership_experience": leadership,
        "cloud_and_deployment": cloud_entries,
        "achievements": achievements,
        "uncertain_items": uncertain_items,
        "missing_information": [],
    }
    if exp_summary_override:
        payload["_stated_experience_override"] = exp_summary_override
    return payload

