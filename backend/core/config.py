"""Environment-driven application configuration with OS-agnostic paths."""
from functools import lru_cache
import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AI Resume Intelligence Agent"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # Storage paths (OS-agnostic)
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    resume_storage_dir: Path = Field(default_factory=lambda: Path("data") / "resumes")
    network_resume_dirs: str = ""  # Comma or semicolon-separated UNC/SMB/NFS paths
    max_resume_file_bytes: int = 25 * 1024 * 1024
    max_pdf_pages: int = 150
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024
    extraction_cache_dir: Path = Field(default_factory=lambda: Path("data") / "extraction_cache")
    log_dir: Path = Field(default_factory=lambda: Path("logs"))
    log_file: Optional[str] = "resume_intelligence.log"

    # Logging
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # Database (PostgreSQL+pgvector in production, SQLite local fallback for zero-setup dev)
    database_url: str = "sqlite:///./data/resume_intelligence.db"
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # Hardware & Resource Overrides (None = automatic hardware-adaptive selection)
    force_cpu: bool = False
    allow_gpu: bool = True
    max_workers: Optional[int] = None
    parse_batch_size: Optional[int] = None
    embedding_batch_size: Optional[int] = None
    low_memory_threshold_mb: int = 1536

    # AI / Privacy Defaults (local-first, cloud opt-in)
    allow_cloud_llm: bool = False
    llm_provider: str = "auto"
    extraction_max_retries: int = 2
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-haiku-5-5"
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_provider: Literal["auto", "sentence_transformers", "hashing"] = "auto"
    embedding_model_version: str = "v1"
    embedding_dimension: int = 384
    chunk_size_chars: int = 800
    chunk_overlap_chars: int = 150
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ocr_engine: Literal["auto", "tesseract", "rapidocr", "none"] = "auto"

    # Autonomous Agent Execution Guardrails
    agent_max_steps: int = 10
    agent_tool_timeout_seconds: float = 10.0
    agent_execution_timeout_seconds: float = 45.0
    agent_require_confirmation_for_reports: bool = True

    # Authentication & Session Security
    auth_secret_key: str = "change-me-in-production-resume-intelligence-secret"
    auth_token_ttl_minutes: int = 480

    # CORS & LAN Access
    lan_mode: bool = False
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080"

    @model_validator(mode="after")
    def _apply_runtime_defaults(self) -> "Settings":
        # Support Vercel / Neon Postgres environment variable names seamlessly
        if self.database_url == "sqlite:///./data/resume_intelligence.db":
            env_pg = (
                os.environ.get("POSTGRES_PRISMA_URL")
                or os.environ.get("POSTGRES_URL")
                or os.environ.get("DATABASE_URL_POOLED")
            )
            if env_pg:
                self.database_url = env_pg

        if self.database_url.startswith("postgres://"):
            self.database_url = "postgresql+psycopg://" + self.database_url.removeprefix("postgres://")
        elif self.database_url.startswith("postgresql://"):
            self.database_url = "postgresql+psycopg://" + self.database_url.removeprefix("postgresql://")

        # On Vercel serverless runtime, only /tmp is writable
        if os.environ.get("VERCEL"):
            tmp_root = Path("/tmp/resume_intel")
            if self.data_dir == Path("data"):
                self.data_dir = tmp_root / "data"
            if self.resume_storage_dir == Path("data") / "resumes":
                self.resume_storage_dir = tmp_root / "data" / "resumes"
            if self.extraction_cache_dir == Path("data") / "extraction_cache":
                self.extraction_cache_dir = tmp_root / "data" / "extraction_cache"
            if self.log_dir == Path("logs"):
                self.log_dir = tmp_root / "logs"
            if self.database_url == "sqlite:///./data/resume_intelligence.db":
                self.database_url = f"sqlite:///{(tmp_root / 'resume_intelligence.db').as_posix()}"
            if "CORS_ORIGINS" not in os.environ and "*" not in self.cors_origins:
                self.cors_origins = "*"

        return self

    def ensure_directories(self) -> None:
        """Create required local working directories safely across OSes."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.resume_storage_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def network_resume_path_list(self) -> list[Path]:
        raw = [p.strip() for p in self.network_resume_dirs.replace(";", ",").split(",") if p.strip()]
        return [Path(p) for p in raw]

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        if self.lan_mode and "*" not in origins:
            return origins
        return origins

    def security_warnings(self) -> list[str]:
        warnings: list[str] = []
        if self.auth_secret_key == "change-me-in-production-resume-intelligence-secret":
            if self.lan_mode or self.app_env == "production":
                warnings.append(
                    "Default AUTH_SECRET_KEY is active in LAN/production mode; generate a random secret."
                )
        if "*" in self.cors_origin_list and (self.lan_mode or self.app_env == "production"):
            warnings.append(
                "Wildcard CORS origin '*' configured in LAN/production mode; specify explicit origins."
            )
        return warnings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

