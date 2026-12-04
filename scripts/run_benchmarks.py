"""Reproducible local performance benchmark harness (CPU-safe, ephemeral SQLite)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.providers import HashingEmbeddingProvider  # noqa: E402
from ai.extraction.extractor import ResumeExtractor  # noqa: E402
from ai.rag.indexer import KnowledgeBaseIndexer  # noqa: E402
from ai.rag.retriever import RAGRetriever  # noqa: E402
from ai.ranking.engine import CandidateRankingEngine  # noqa: E402
from backend.core.config import Settings, get_settings  # noqa: E402
from backend.core.hardware import HardwareProfiler  # noqa: E402
from database.session import get_engine, init_db_session  # noqa: E402


def run_benchmarks(resume_count: int = 300, concurrent_queries: int = 24) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        db_path = tmp / "bench.db"
        import os

        os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
        os.environ["DATA_DIR"] = str(tmp / "data")
        os.environ["RESUME_STORAGE_DIR"] = str(tmp / "data" / "resumes")
        os.environ["EXTRACTION_CACHE_DIR"] = str(tmp / "cache")
        os.environ["LOG_DIR"] = str(tmp / "logs")
        os.environ["EMBEDDING_PROVIDER"] = "hashing"
        os.environ["EMBEDDING_DIMENSION"] = "128"
        get_settings.cache_clear()

        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        settings = Settings(
            database_url=os.environ["DATABASE_URL"],
            extraction_cache_dir=tmp / "cache",
            embedding_provider="hashing",
            embedding_dimension=128,
            _env_file=None,
        )
        session_factory = init_db_session(settings)
        embedder = HashingEmbeddingProvider(dimension=128)
        extractor = ResumeExtractor(settings=settings)
        hw = HardwareProfiler.collect(tmp)

        db = session_factory()
        indexer = KnowledgeBaseIndexer(db, embedder)

        t_ingest_start = time.perf_counter()
        for i in range(resume_count):
            domain = ("Healthcare", "FinTech", "Manufacturing", "Cloud")[i % 4]
            skill = ("PyTorch", "FastAPI", "Kubernetes", "PostgreSQL", "Python")[i % 5]
            page = (
                f"Engineer {i}\neng{i}@bench.local\n"
                f"Senior {skill} Developer at BenchCorp{i} ({domain}) 2019-01 to 2024-01.\n"
                f"Designed scalable {skill} pipelines for {domain} workloads on AWS and Docker."
            )
            prof = extractor.extract(pages=[page], provider_name="local_fallback", use_cache=False)
            cand = indexer.upsert_candidate(prof, content_hash=f"bench_{i}")
            indexer.index_chunks(candidate_id=cand.id, pages=[page], chunk_size=600, chunk_overlap=100, embed_batch_size=32)
        db.commit()
        ingest_sec = time.perf_counter() - t_ingest_start

        # Concurrent hybrid search benchmark
        def _search_task(q_idx: int) -> float:
            t0 = time.perf_counter()
            s = session_factory()
            try:
                RAGRetriever(s, embedder).search("Python Healthcare AWS Docker", mode="hybrid", limit=10)
            finally:
                s.close()
            return (time.perf_counter() - t0) * 1000.0

        t_conc_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            latencies_ms = list(pool.map(_search_task, range(concurrent_queries)))
        conc_wall_sec = time.perf_counter() - t_conc_start

        # Ranking latency across seeded pool
        t_rank_start = time.perf_counter()
        ranked = CandidateRankingEngine(db, embedder).rank("Python Healthcare AWS Docker", limit=20)
        rank_ms = (time.perf_counter() - t_rank_start) * 1000.0
        db.close()
        get_engine().dispose()

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        return {
            "environment": {
                "os": f"{hw.os.system} {hw.os.release}",
                "cpu_arch": hw.cpu.architecture,
                "logical_cores": hw.cpu.logical_cores,
                "ram_total_mb": hw.memory.total_bytes // (1024 * 1024),
                "execution_mode": "cpu (hashing 128d + SQLite WAL)",
            },
            "ingestion": {
                "resumes_indexed": resume_count,
                "total_seconds": round(ingest_sec, 3),
                "resumes_per_second": round(resume_count / max(ingest_sec, 1e-6), 2),
            },
            "concurrent_search": {
                "queries": concurrent_queries,
                "workers": 8,
                "total_wall_seconds": round(conc_wall_sec, 3),
                "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
                "p95_latency_ms": round(sorted_lat[p95_idx], 2),
            },
            "ranking": {
                "top_returned": len(ranked.recommended_for_review),
                "latency_ms": round(rank_ms, 2),
            },
        }


if __name__ == "__main__":
    print(json.dumps(run_benchmarks(), indent=2))
