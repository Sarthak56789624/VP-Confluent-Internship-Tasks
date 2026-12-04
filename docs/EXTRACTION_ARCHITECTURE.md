# Phase 3: AI-Powered Resume Information Extraction

## Overview
Converts unstructured resume text or page-segmented OCR/parser output into validated, evidence-grounded `CandidateProfile` records without inventing missing information.

## Core Modules
- [ai/extraction/schema.py](../ai/extraction/schema.py) — Extensible Pydantic v2 `CandidateProfile` schema covering contact, claimed vs demonstrated skills, employment history, deterministic `ExperienceSummary`, education, certifications, projects, industries, tools, leadership, cloud/deployment, achievements, `uncertain_items`, `missing_information`, and `extensions`.
- [ai/extraction/experience.py](../ai/extraction/experience.py) — Deterministic interval-merging engine (`compute_experience_summary`) that normalizes date strings, prevents double-counting overlapping jobs, separates internships, and distinguishes real employment gaps from missing-date roles.
- [ai/providers/adapters.py](../ai/providers/adapters.py) — Configurable LLM adapters (`OllamaProvider` local default, `RuleBasedFallbackProvider` local fallback, plus opt-in cloud `GeminiProvider`, `AnthropicProvider`, and `OpenAICompatibleProvider`).
- [ai/extraction/cache.py](../ai/extraction/cache.py) — Disk-backed cache (`ExtractionCache`) keyed by `(content_sha256, schema_version, prompt_version, provider_scope)`.
- [ai/extraction/extractor.py](../ai/extraction/extractor.py) — `ResumeExtractor` handling retries (validation repair + backoff), provider fallback chains, verbatim evidence & page grounding, claimed-vs-demonstrated skill verification, and uncertainty flagging.
- [backend/api/routes/extraction.py](../backend/api/routes/extraction.py) — FastAPI endpoints (`POST /api/v1/extract`, `GET /api/v1/candidates`, `GET /api/v1/candidates/{candidate_id}`) backed by Alembic migration `0002_phase3_candidates`.

