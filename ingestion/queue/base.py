"""Abstract persistent queue supporting pause, resume, and retry."""
from abc import ABC, abstractmethod


class IngestionQueue(ABC):
    """Disk-backed queue contract implemented over SQLite/PostgreSQL in Phase 2."""

    @abstractmethod
    def enqueue(self, job_id: str, source_uri: str, file_hash: str) -> None:
        """Persist an item for processing."""

    @abstractmethod
    def pause_job(self, job_id: str) -> None:
        """Pause processing for a running job."""

    @abstractmethod
    def resume_job(self, job_id: str) -> None:
        """Resume a paused job."""

