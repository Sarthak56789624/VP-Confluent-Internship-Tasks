# Phase 6: Autonomous AI Recruitment Agent (LangGraph)

## Implemented Tools (`agent/tools.py`)
- `search_candidates`: Hybrid/deterministic candidate lookup.
- `filter_by_experience`: Filters candidates by `min_years`, `max_years`, and `exclude_internships`.
- `search_skills`: Searches `candidate_skills` (`demonstrated` / `claimed`) and resume text.
- `search_industry`: Matches domain/industry experience across normalized tables and profiles.
- `search_projects`: Searches `candidate_projects` and `resume_chunks` (`section='projects'`).
- `calculate_experience`: Recomputes overlap-free tenure, overlaps, gaps, and missing-date roles.
- `compare_candidates`: Side-by-side comparison across shortlisted candidates.
- `get_resume_evidence`: Fetches verbatim resume quotes, page numbers, sections, and uncertain flags.
- `generate_candidate_report`: Produces structured HR recommendation report (gated by human confirmation).

## Guardrails & State Management (`agent/autonomous.py`, `backend/api/routes/reasoning.py`)
- **Multi-Step LangGraph Workflow**: `understand_query` → `plan_tools` → `execute_tool_step` loop → `synthesize`.
- **Loop & Timeout Safety**: Enforces `AGENT_MAX_STEPS`, duplicate `(tool, args)` cycle detection, per-tool `ToolRunner` timeout (`AGENT_TOOL_TIMEOUT_SECONDS`), and overall execution budget (`AGENT_EXECUTION_TIMEOUT_SECONDS`).
- **Graceful Tool Failure Handling**: Failed/timed-out tools return structured errors in `tool_history` & `errors` without crashing or fabricating data.
- **Human Confirmation**: Sensitive actions (`generate_candidate_report`) pause with `status="awaiting_confirmation"` until approved via `POST /api/v1/agent/confirm` or a `"confirm"` follow-up turn.
- **Audit Trail**: Every tool invocation, failure, timeout, and confirmation decision is persisted in `audit_logs` and queryable at `GET /api/v1/agent/audit/{conversation_id}`.

