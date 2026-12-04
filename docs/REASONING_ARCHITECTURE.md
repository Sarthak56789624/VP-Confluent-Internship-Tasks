# Phase 5: Natural Language Understanding & LLM Reasoning

## Safety & Determinism Principles
- **No Raw SQL from LLMs**: LLMs only produce JSON validated against `SearchSpecification` ([agent/spec.py](../agent/spec.py)).
- **Deterministic Execution** ([agent/executor.py](../agent/executor.py)): Years-of-experience ranges, approximate bounds, boolean `AND`/`OR`/`NOT` ASTs, exclusions, leadership/cloud/AI-project predicates, and missing-preferred filtering execute deterministically over SQLAlchemy + RAG retrieval.
- **Local & Cloud Support**: Uses `StructuredLLMClient` ([ai/llm/client.py](../ai/llm/client.py)) with `ProviderRegistry` (`ALLOW_CLOUD_LLM` opt-in) and deterministic `parse_hr_query_deterministic` fallback ([agent/parser.py](../agent/parser.py)).
- **LangGraph Orchestration** ([agent/graph.py](../agent/graph.py)): Routes between `understand_query`, `clarify`, `execute_search`, `execute_similar`, and `execute_compare`, preserving multi-turn state in `conversations` and `conversation_messages` (migration `0004`).

