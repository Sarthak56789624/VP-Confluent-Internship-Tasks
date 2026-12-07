"""Database engine, session factory, and health verification."""
from collections.abc import Generator
import os
from pathlib import Path
from typing import Optional

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import Settings, get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _ensure_sqlite_parent(database_url: str) -> None:
    if database_url.startswith("sqlite:///"):
        raw_path = database_url.removeprefix("sqlite:///")
        if raw_path and raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def build_engine(settings: Optional[Settings] = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    cfg = settings or get_settings()
    _ensure_sqlite_parent(cfg.database_url)
    if cfg.database_url.startswith("sqlite"):
        engine = create_engine(
            cfg.database_url,
            connect_args={"check_same_thread": False, "timeout": 30},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA cache_size=-64000")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.close()

        return engine
    return create_engine(
        cfg.database_url,
        pool_size=cfg.db_pool_size,
        max_overflow=cfg.db_max_overflow,
        pool_pre_ping=True,
        future=True,
    )


_ENGINE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker[Session]] = None


def init_db_session(settings: Optional[Settings] = None) -> sessionmaker[Session]:
    """Initialize global engine and session factory."""
    global _ENGINE, _SESSION_FACTORY
    cfg = settings or get_settings()
    if os.environ.get("VERCEL"):
        cfg.ensure_directories()
    _ENGINE = build_engine(cfg)
    if (os.environ.get("VERCEL") or os.environ.get("AUTO_MIGRATE", "").lower() == "true") and not inspect(
        _ENGINE
    ).has_table("users"):
        try:
            from alembic import command
            from alembic.config import Config

            alembic_ini = Path(__file__).resolve().parent.parent / "alembic.ini"
            if alembic_ini.is_file():
                acfg = Config(str(alembic_ini))
                acfg.set_main_option("sqlalchemy.url", cfg.database_url)
                command.upgrade(acfg, "head")
        except Exception:
            pass
    _SESSION_FACTORY = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False, future=True)
    return _SESSION_FACTORY


def get_engine(settings: Optional[Settings] = None) -> Engine:
    global _ENGINE
    if _ENGINE is None:
        init_db_session(settings)
    assert _ENGINE is not None
    return _ENGINE


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    if _SESSION_FACTORY is None:
        init_db_session()
    assert _SESSION_FACTORY is not None
    db = _SESSION_FACTORY()
    try:
        yield db
    finally:
        db.close()


def check_db_connection(engine: Optional[Engine] = None) -> tuple[bool, str]:
    """Verify database connectivity with a lightweight SELECT 1 probe."""
    target = engine or get_engine()
    try:
        with target.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, target.dialect.name
    except Exception as exc:
        return False, str(exc)

