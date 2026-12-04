# Phase 4: Database, Embedding & RAG Infrastructure

## Normalized Schema & Indexes (`database/models.py`, Migration `0003`)
- **Normalized Tables**: `candidates`, `candidate_experiences`, `candidate_skills`, `candidate_projects`, `candidate_certifications`, `embedding_models`, and `resume_chunks`.
- **PostgreSQL + pgvector**: Uses `CREATE EXTENSION IF NOT EXISTS vector`, `pgvector` `Vector` column type via `FlexibleVector`, `GIN (to_tsvector('english', content))` full-text index, and B-tree indexes on `total_full_time_years`, `(normalized_name, competency_type)`, `industry`, `normalized_name` (certifications), `(candidate_id, chunk_index)`, `(embedding_model, embedding_version)`, and `(section, page_number)`.
- **Unbounded Growth**: No hardcoded candidate or chunk cap; queries execute with SQL filters, `LIMIT/OFFSET` pagination, and bounded cursor streaming (`scan_batch_size`) so the entire collection is never loaded into RAM.

## Chunking, Configurable Embeddings & Model Versioning
- **Overlapping Page Chunker** (`ai/rag/chunker.py`): Configurable `CHUNK_SIZE_CHARS` and `CHUNK_OVERLAP_CHARS` preserving `page_number`, detected `section`, and `chunk_hash`.
- **CPU-Only & GPU Fallback Embeddings** (`ai/embeddings/providers.py`): `SentenceTransformerEmbeddingProvider` (with `run_with_cpu_fallback`) and deterministic CPU-only `HashingEmbeddingProvider` fallback. All vectors are strictly checked by `validate_embedding_dimensions()`.
- **Incremental Updates & Re-Embedding** (`ai/rag/indexer.py`): `KnowledgeBaseIndexer.index_chunks()` skips unchanged chunks matching `(chunk_hash, embedding_model, embedding_version, embedding_dim)`. `reembed_outdated_chunks()` streams outdated rows in bounded batches when upgrading embedding models or versions.

## Hybrid Retrieval & Optional Reranking (`ai/rag/retriever.py`)
- Supports `keyword`, `semantic`, and `hybrid` (Reciprocal Rank Fusion) retrieval with SQL metadata filters (`min_years`, `max_years`, `skills`, `competency_type`, `industry`, `certification`, `section`, `page_number`), optional reranking (`LexicalOverlapReranker` / `CrossEncoderReranker`), and pagination (`limit`, `offset`).

