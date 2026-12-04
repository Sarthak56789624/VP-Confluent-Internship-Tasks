"""Abstract parser interface for PDF, DOCX, DOC, RTF, TXT, and OCR fallback."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import BinaryIO


@dataclass
class ParsedDocument:
    text: str
    page_count: int = 1
    used_ocr: bool = False
    language: str = "unknown"
    metadata: dict[str, str] = field(default_factory=dict)


class DocumentParser(ABC):
    """Contract implemented per resume format."""

    supported_mime_types: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, stream: BinaryIO, *, file_name: str) -> ParsedDocument:
        """Extract text and page metadata from a binary resume stream."""

