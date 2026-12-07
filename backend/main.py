"""FastAPI application entrypoint for AI Resume Intelligence Agent."""
import json
import os
from pathlib import Path
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import inspect

from backend.api.routes import admin, auth, extraction, health, ingestion, rag, ranking, reasoning, system
from backend.core.config import get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.hardware import HardwareProfiler
from backend.core.logging import configure_logging, get_logger
from backend.core.resources import ResourceManager
from database.models import SystemConfigRecord
from database.session import init_db_session

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    configure_logging(
        level=settings.log_level,
        log_format=settings.log_format,
        log_dir=settings.log_dir,
        log_file=settings.log_file,
    )
    session_factory = init_db_session(settings)
    if os.environ.get("VERCEL") or os.environ.get("AUTO_MIGRATE", "").lower() == "true":
        try:
            engine = session_factory.kw.get("bind")
            if engine is not None and not inspect(engine).has_table("users"):
                from alembic import command
                from alembic.config import Config

                alembic_ini = Path(__file__).resolve().parent.parent / "alembic.ini"
                if alembic_ini.is_file():
                    cfg = Config(str(alembic_ini))
                    cfg.set_main_option("sqlalchemy.url", settings.database_url)
                    command.upgrade(cfg, "head")
        except Exception as exc:
            logger.warning("Auto-migration skipped/failed: %s", exc)
    # Restore persisted AI config overrides from DB across server restarts
    try:
        db = session_factory()
        try:
            cfg_row = db.get(SystemConfigRecord, "ai_config")
            if cfg_row is not None:
                saved = json.loads(cfg_row.value_json)
                for field in (
                    "allow_cloud_llm",
                    "llm_provider",
                    "embedding_provider",
                    "embedding_model",
                    "chunk_size_chars",
                    "chunk_overlap_chars",
                    "reranker_enabled",
                    "force_cpu",
                ):
                    if field in saved:
                        setattr(settings, field, saved[field])
        finally:
            db.close()
    except Exception:
        pass
    profile = HardwareProfiler.collect(settings.resume_storage_dir)
    plan = ResourceManager.build_plan(profile, settings)
    app.state.hardware_profile = profile
    app.state.resource_plan = plan
    logger.info(
        "Started %s on %s (%s) | device=%s | workers=%d | parse_batch=%d | embed_batch=%d",
        settings.app_name,
        profile.os.family,
        profile.cpu.architecture,
        plan.execution_device,
        plan.worker_concurrency,
        plan.parse_batch_size,
        plan.embedding_batch_size,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(system.router)
    app.include_router(admin.router)
    app.include_router(ingestion.router)
    app.include_router(extraction.router)
    app.include_router(rag.router)
    app.include_router(reasoning.router)
    app.include_router(ranking.router)
    return app


app = create_app()

