"""Configurable overlapping text chunker preserving page numbers and section metadata."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("experience", re.compile(r"^(?:(?:(?:work|professional)\s+)?experience|employment(?:\s+history)?|career\s+history)$", re.I)),
    ("skills", re.compile(r"^(?:(?:(?:technical|core)\s+)?skills|competencies|tools(?:\s+and\s+technologies)?)$", re.I)),
    ("education", re.compile(r"^(?:education|academic\s+qualifications?)$", re.I)),
    ("certifications", re.compile(r"^(?:certifications?|licenses?(?:\s+&\s+certifications)?)$", re.I)),
    ("projects", re.compile(r"^(?:(?:key\s+)?projects?)$", re.I)),
    ("achievements", re.compile(r"^(?:achievements?|awards?|honors?)$", re.I)),
    ("summary", re.compile(r"^(?:(?:professional\s+)?summary|profile|objective)$", re.I)),
]


@dataclass(frozen=True)
class ChunkPayload:
    chunk_index: int
    content: str
    page_number: int
    section: str
    chunk_hash: str


def detect_section_heading(line: str) -> str | None:
    """Return normalized section name if line looks like a resume section header."""
    cleaned = line.strip().rstrip(":").strip()
    if not cleaned or len(cleaned) > 60:
        return None
    for section_name, pattern in SECTION_PATTERNS:
        if pattern.match(cleaned):
            return section_name
    return None


def _split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks: list[str] = []
    start = 0
    step_guard = 0
    while start < len(clean):
        step_guard += 1
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            ws = clean.rfind(" ", start + max(1, chunk_size // 2), end)
            if ws > start:
                end = ws
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start
        if step_guard > 100_000:
            break
    return chunks


def chunk_pages(
    pages: list[str],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[ChunkPayload]:
    """Split page texts into overlapping chunks preserving page numbers and section metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    result: list[ChunkPayload] = []
    current_section = "summary"
    chunk_idx = 0

    for page_num, page_text in enumerate(pages, start=1):
        if not page_text or not page_text.strip():
            continue

        # Segment page into (section, block_text) blocks
        blocks: list[tuple[str, list[str]]] = []
        active_lines: list[str] = []
        for raw_line in page_text.splitlines():
            detected = detect_section_heading(raw_line)
            if detected:
                if active_lines:
                    blocks.append((current_section, active_lines))
                    active_lines = []
                current_section = detected
                active_lines.append(raw_line.strip())
            else:
                if raw_line.strip():
                    active_lines.append(raw_line.strip())
        if active_lines:
            blocks.append((current_section, active_lines))

        for section_name, lines in blocks:
            block_text = "\n".join(lines)
            for piece in _split_with_overlap(block_text, chunk_size, chunk_overlap):
                chunk_hash = hashlib.sha256(
                    f"{page_num}|{section_name}|{piece}".encode("utf-8")
                ).hexdigest()
                result.append(
                    ChunkPayload(
                        chunk_index=chunk_idx,
                        content=piece,
                        page_number=page_num,
                        section=section_name,
                        chunk_hash=chunk_hash,
                    )
                )
                chunk_idx += 1

    return result

