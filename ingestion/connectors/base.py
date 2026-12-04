"""Abstract storage connector yielding resume items via streaming pagination."""
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, Optional


@dataclass(frozen=True)
class SourceItem:
    external_id: str
    source_uri: str
    file_name: str
    mime_type: str
    modified_at: Optional[datetime]
    size_bytes: Optional[int]


class StorageConnector(ABC):
    """Streaming interface for local directories, network shares, and cloud drives."""

    @abstractmethod
    def iter_items(self) -> Iterator[SourceItem]:
        """Yield discovered files lazily without loading all metadata into RAM."""

    @abstractmethod
    def open_stream(self, item: SourceItem) -> BinaryIO:
        """Open a binary stream to read/hash a file without copying originals permanently."""

