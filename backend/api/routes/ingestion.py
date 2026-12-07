"""Storage sources, resume repository, real file ingestion jobs, and resume preview endpoints."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import mimetypes
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from docx import Document
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from pypdf import PdfReader
from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from ai.embeddings.providers import build_embedding_provider
from ai.extraction.extractor import ResumeExtractor
from ai.extraction.schema import CandidateProfile
from ai.rag.indexer import KnowledgeBaseIndexer
from backend.core.auth import get_current_user, require_roles
from backend.core.config import Settings, get_settings
from backend.core.exceptions import DocumentProcessingError
from backend.core.hardware import HardwareProfiler
from backend.core.logging import get_logger
from backend.core.resources import ResourceManager
from database.models import (
    AuditLog,
    CandidateCertificationRecord,
    CandidateExperienceRecord,
    CandidateProfileRecord,
    CandidateProjectRecord,
    CandidateSkillRecord,
    HumanReviewRecord,
    IngestionJob,
    ResumeChunkRecord,
    ResumeRecord,
    StorageSource,
    UserRecord,
)
from database.session import get_db

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["ingestion"])

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".rtf", ".txt", ".md"}
FORBIDDEN_SYSTEM_PREFIXES = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/system",
    "/library",
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
)


class CreateSourceRequest(BaseModel):
    name: str
    source_type: Literal["local", "network", "gdrive"] = "local"
    location_uri: str


class StartIngestionRequest(BaseModel):
    source_id: str
    reprocess_existing: bool = False


class UploadResumeRequest(BaseModel):
    file_name: str
    content_base64: str
    source_name: str = "Browser Upload"


def _validate_source_location(
    source_type: str, location_uri: str, settings: Settings
) -> Path | None:
    """Validate local/network directory URIs against traversal and sensitive OS paths."""
    raw = location_uri.strip()
    if not raw or "\x00" in raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid storage source path.",
        )
    if source_type == "gdrive":
        return None

    candidate_path = Path(raw)
    if ".." in candidate_path.parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal segments ('..') are not allowed in storage sources.",
        )
    resolved = candidate_path.resolve()
    posix_lower = resolved.as_posix().lower()
    if resolved == resolved.parent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Scanning filesystem root directory is forbidden.",
        )
    for prefix in FORBIDDEN_SYSTEM_PREFIXES:
        if posix_lower == prefix or posix_lower.startswith(prefix + "/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Access to protected OS system directories is forbidden.",
            )

    if source_type == "network" and settings.network_resume_path_list:
        allowed = [p.resolve() for p in settings.network_resume_path_list]
        if not any(resolved.is_relative_to(root) for root in allowed):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Network source path must reside within configured NETWORK_RESUME_DIRS.",
            )
    return resolved


def _try_ocr_or_pymupdf_pdf(data: bytes, max_pages: int) -> list[str]:
    """Optional PyMuPDF text / Tesseract OCR fallback for image-based PDFs."""
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=data, filetype="pdf")
        pages: list[str] = []
        for page in doc[:max_pages]:
            txt = (page.get_text("text") or "").strip()
            if not txt:
                try:
                    import pytesseract  # type: ignore
                    from PIL import Image  # type: ignore

                    pix = page.get_pixmap(dpi=150)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    txt = (pytesseract.image_to_string(img) or "").strip()
                except Exception:
                    pass
            if txt:
                pages.append(txt)
        return pages
    except Exception:
        return []


def _parse_doc_or_rtf(suffix: str, data: bytes) -> str:
    raw_text = data.decode("latin-1", errors="ignore")
    if suffix == ".rtf":
        cleaned = re.sub(r"\\[a-zA-Z]+\d*\s?|{\\[^}]+}|[{}]", " ", raw_text)
        return re.sub(r"\s+", " ", cleaned).strip()
    # Legacy binary .doc fallback: extract readable ASCII + UTF-16LE text runs
    ascii_runs = re.findall(r"[A-Za-z0-9@.,:;()/\-\s]{6,}", raw_text)
    utf16_runs = re.findall(r"[A-Za-z0-9@.,:;()/\-\s]{6,}", data.decode("utf-16le", errors="ignore"))
    combined = "\n".join(s.strip() for s in [*ascii_runs, *utf16_runs] if s.strip())
    return combined[:150_000]


def _parse_file_bytes(
    file_name: str,
    data: bytes,
    settings: Optional[Settings] = None,
    *,
    allow_scanned_pdf_fallback: bool = True,
) -> tuple[list[str], str, bool]:
    """Return (pages, mime_type, needs_multimodal_pdf_ocr)."""
    cfg = settings or get_settings()
    if not data:
        raise DocumentProcessingError("Uploaded resume file is empty.")
    if len(data) > cfg.max_resume_file_bytes:
        raise DocumentProcessingError(
            f"Resume exceeds maximum allowed size ({cfg.max_resume_file_bytes} bytes)."
        )

    suffix = Path(file_name).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            total_pages = len(reader.pages)
            pages = [(p.extract_text() or "").strip() for p in reader.pages[: cfg.max_pdf_pages]]
        except Exception as exc:
            raise DocumentProcessingError(f"Corrupted or unreadable PDF document: {exc}") from exc
        clean_pages = [p for p in pages if p]
        if not clean_pages:
            clean_pages = _try_ocr_or_pymupdf_pdf(data, cfg.max_pdf_pages)
        if clean_pages:
            return clean_pages, "application/pdf", False
        if not allow_scanned_pdf_fallback:
            raise DocumentProcessingError("PDF contains no extractable text.")
        # Valid readable PDF with scanned image pages (no selectable text layer)
        placeholder = (
            f"Name : {Path(file_name).stem.replace('_', ' ')}\n"
            f"[Scanned image PDF document '{file_name}' ({total_pages} page(s)); "
            f"selectable text absent. Enable Cloud Gemini Vision or install Tesseract OCR for full text extraction.]"
        )
        return [placeholder], "application/pdf", True

    if suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = zf.infolist()
                if len(infos) > 5000:
                    raise DocumentProcessingError("DOCX archive exceeds safe entry limit.")
                total_uncompressed = sum(info.file_size for info in infos)
                if total_uncompressed > cfg.max_docx_uncompressed_bytes:
                    raise DocumentProcessingError(
                        "DOCX uncompressed content exceeds safety limit (potential zip bomb)."
                    )
            doc = Document(io.BytesIO(data))
            lines = [p.text for p in doc.paragraphs if p.text.strip()]
            lines += [c.text for t in doc.tables for row in t.rows for c in row.cells if c.text.strip()]
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(f"Corrupted or malicious DOCX document: {exc}") from exc
        if not lines:
            raise DocumentProcessingError("DOCX contains no extractable text.")
        return ["\n".join(lines)], "application/vnd.openxmlformats-officedocument.wordprocessingml.document", False

    if suffix in (".doc", ".rtf"):
        extracted = _parse_doc_or_rtf(suffix, data)
        if not extracted.strip():
            raise DocumentProcessingError(f"{suffix.upper()} file contains no readable text.")
        return [extracted], ("application/rtf" if suffix == ".rtf" else "application/msword"), False

    text = data.decode("utf-8", errors="replace").replace("\x00", "")
    if not text.strip():
        raise DocumentProcessingError("Text resume contains no readable content.")
    mime = mimetypes.guess_type(file_name)[0] or "text/plain"
    return [text], mime, False


@dataclass
class _PreparedResume:
    file_name: str
    mime_type: str
    file_hash: str
    profile: CandidateProfile
    index_pages: list[str]


def _worker_pool_size(settings: Settings) -> int:
    if settings.max_workers is not None:
        return max(1, min(8, settings.max_workers))
    try:
        plan = ResourceManager.build_plan(HardwareProfiler.collect(settings.data_dir), settings)
        return max(1, min(8, plan.worker_concurrency))
    except Exception:
        return max(1, min(4, (os.cpu_count() or 2)))


def _build_index_pages(
    file_name: str,
    pages: list[str],
    needs_multimodal: bool,
    profile: CandidateProfile,
) -> list[str]:
    if needs_multimodal and (profile.skills or profile.experience or profile.education):
        summary_lines = [
            f"Candidate: {profile.contact.full_name or file_name}",
            f"Contact: {profile.contact.email or ''} | {profile.contact.phone or ''} | {profile.contact.location or ''}",
            f"Total Experience: {profile.experience_summary.total_full_time_years} years",
            "Skills: " + ", ".join(f"{s.name} ({s.competency_type})" for s in profile.skills),
            "Education: "
            + "; ".join(
                f"{e.degree or ''} {e.field_of_study or ''} {e.institution or ''}".strip()
                for e in profile.education
            ),
            "Certifications: " + ", ".join(c.name for c in profile.certifications),
            "Experience:\n"
            + "\n".join(
                f"- {ex.job_title or ''} @ {ex.company or ''} ({ex.start_date_raw or ''} - {ex.end_date_raw or ''}): {'; '.join(ex.responsibilities)}"
                for ex in profile.experience
            ),
        ]
        return ["\n".join(line for line in summary_lines if line.strip())]
    return list(pages)


def _prepare_resume_payload(
    *,
    file_name: str,
    data: Optional[bytes],
    settings: Settings,
    force_reextract: bool = False,
    fallback_pages: Optional[list[str]] = None,
    existing_hash: Optional[str] = None,
    existing_mime: Optional[str] = None,
) -> _PreparedResume:
    """Thread-safe CPU/AI parsing & structured extraction without DB session access."""
    extractor = ResumeExtractor(settings=settings)
    if fallback_pages is not None:
        pages = list(fallback_pages)
        mime_type = existing_mime or "application/pdf"
        file_hash = existing_hash or hashlib.sha256("\n\n".join(pages).encode("utf-8")).hexdigest()
        profile = extractor.extract(pages=pages, use_cache=not force_reextract)
        index_pages = list(pages)
    else:
        assert data is not None
        file_hash = existing_hash or hashlib.sha256(data).hexdigest()
        pages, mime_type, needs_multimodal = _parse_file_bytes(
            file_name, data, settings=settings, allow_scanned_pdf_fallback=True
        )
        profile = extractor.extract(
            pages=pages,
            pdf_bytes=data if (needs_multimodal and mime_type == "application/pdf") else None,
            use_cache=not force_reextract,
        )
        index_pages = _build_index_pages(file_name, pages, needs_multimodal, profile)

    return _PreparedResume(
        file_name=file_name,
        mime_type=mime_type,
        file_hash=file_hash,
        profile=profile,
        index_pages=index_pages,
    )


def _persist_prepared_resume(
    db: Session,
    *,
    prepared: _PreparedResume,
    source_id: str,
    source_uri: str,
    settings: Settings,
    existing: Optional[ResumeRecord] = None,
) -> tuple[ResumeRecord, str]:
    if existing is None:
        resume = ResumeRecord(
            source_id=source_id,
            source_uri=source_uri,
            file_name=prepared.file_name,
            mime_type=prepared.mime_type,
            file_hash=prepared.file_hash,
            status="indexed",
        )
        db.add(resume)
        db.flush()
    else:
        resume = existing
        resume.source_uri = source_uri
        resume.mime_type = prepared.mime_type
        resume.status = "indexed"

    embedder = build_embedding_provider(settings)
    indexer = KnowledgeBaseIndexer(db, embedder)
    existing_cand = (
        db.execute(select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == resume.id))
        .scalars()
        .first()
    )
    cand = indexer.upsert_candidate(
        prepared.profile,
        content_hash=prepared.file_hash,
        resume_id=resume.id,
        candidate_id=existing_cand.id if existing_cand else None,
    )
    indexer.index_chunks(
        candidate_id=cand.id,
        pages=prepared.index_pages,
        resume_id=resume.id,
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        embed_batch_size=settings.embedding_batch_size or 16,
    )
    return resume, "reextracted" if existing is not None else "indexed"


def _ingest_single_file(
    db: Session,
    *,
    source_id: str,
    source_uri: str,
    file_name: str,
    data: bytes,
    force_reextract: bool = False,
) -> tuple[ResumeRecord, str]:
    file_hash = hashlib.sha256(data).hexdigest()
    existing = (
        db.execute(
            select(ResumeRecord).where(
                ResumeRecord.source_id == source_id,
                ResumeRecord.file_hash == file_hash,
            )
        )
        .scalars()
        .first()
    )
    if existing is not None and not force_reextract:
        existing_cand = (
            db.execute(select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == existing.id))
            .scalars()
            .first()
        )
        if existing_cand is not None and existing_cand.total_full_time_years > 0:
            return existing, "skipped_duplicate"

    settings = get_settings()
    prepared = _prepare_resume_payload(
        file_name=file_name,
        data=data,
        settings=settings,
        force_reextract=force_reextract,
        existing_hash=file_hash,
    )
    return _persist_prepared_resume(
        db,
        prepared=prepared,
        source_id=source_id,
        source_uri=source_uri,
        settings=settings,
        existing=existing,
    )


@router.get("/sources")
def list_sources(
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.execute(select(StorageSource).order_by(StorageSource.created_at.desc())).scalars().all()
    return {
        "items": [
            {
                "id": r.id,
                "name": r.name,
                "source_type": r.source_type,
                "location_uri": r.location_uri,
                "is_paused": r.is_paused,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@router.post("/sources")
def create_source(
    payload: CreateSourceRequest,
    admin_user: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    resolved = _validate_source_location(payload.source_type, payload.location_uri, settings)
    canonical_uri = str(resolved) if resolved is not None else payload.location_uri.strip()

    src = StorageSource(
        name=payload.name.strip(),
        source_type=payload.source_type,
        location_uri=canonical_uri,
    )
    db.add(src)
    db.flush()
    db.add(
        AuditLog(
            actor=admin_user.email,
            action="create_storage_source",
            resource_type="storage_source",
            resource_id=src.id,
            details_json=json.dumps({"name": src.name, "source_type": src.source_type}),
        )
    )
    db.commit()
    return {
        "id": src.id,
        "name": src.name,
        "source_type": src.source_type,
        "location_uri": src.location_uri,
        "is_paused": src.is_paused,
    }


@router.get("/resumes")
def list_resumes(
    search: str = "",
    status_filter: str = "",
    limit: int = 50,
    offset: int = 0,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    stmt = select(ResumeRecord).order_by(ResumeRecord.created_at.desc())
    if search.strip():
        q_like = f"%{search.strip().lower()}%"
        stmt = stmt.where(
            or_(
                func.lower(ResumeRecord.file_name).like(q_like),
                func.lower(ResumeRecord.source_uri).like(q_like),
            )
        )
    if status_filter.strip():
        stmt = stmt.where(ResumeRecord.status == status_filter.strip())

    total = db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    rows = db.execute(stmt.offset(offset).limit(min(limit, 200))).scalars().all()

    items = []
    for r in rows:
        cand = (
            db.execute(select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == r.id))
            .scalars()
            .first()
        )
        items.append(
            {
                "id": r.id,
                "source_id": r.source_id,
                "file_name": r.file_name,
                "mime_type": r.mime_type,
                "source_uri": r.source_uri,
                "file_hash": r.file_hash,
                "status": r.status,
                "candidate_id": cand.id if cand else None,
                "candidate_name": cand.full_name if cand else None,
                "total_full_time_years": cand.total_full_time_years if cand else None,
                "created_at": r.created_at.isoformat(),
            }
        )
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def _delete_resume_record(db: Session, resume: ResumeRecord, settings: Settings) -> bool:
    """Delete a resume row, its candidate profile, and its chunks; unlink uploaded copy if inside app storage."""
    db.execute(delete(ResumeChunkRecord).where(ResumeChunkRecord.resume_id == resume.id))
    cands = (
        db.execute(select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == resume.id))
        .scalars()
        .all()
    )
    for cand in cands:
        db.execute(delete(CandidateExperienceRecord).where(CandidateExperienceRecord.candidate_id == cand.id))
        db.execute(delete(CandidateSkillRecord).where(CandidateSkillRecord.candidate_id == cand.id))
        db.execute(delete(CandidateProjectRecord).where(CandidateProjectRecord.candidate_id == cand.id))
        db.execute(delete(CandidateCertificationRecord).where(CandidateCertificationRecord.candidate_id == cand.id))
        db.execute(delete(HumanReviewRecord).where(HumanReviewRecord.candidate_id == cand.id))
        db.execute(delete(ResumeChunkRecord).where(ResumeChunkRecord.candidate_id == cand.id))
        db.delete(cand)
    db.delete(resume)

    removed_copy = False
    try:
        storage_root = settings.resume_storage_dir.resolve()
        src_path = Path(resume.source_uri).resolve()
        if src_path.is_file() and src_path.is_relative_to(storage_root):
            src_path.unlink(missing_ok=True)
            removed_copy = True
    except Exception:
        pass
    return removed_copy


@router.delete("/resumes/{resume_id}")
def delete_resume(
    resume_id: str,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    """Remove a resume, its candidate profile, and indexed chunks cleanly (origin folders untouched)."""
    resume = db.get(ResumeRecord, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found")
    settings = get_settings()
    fname = resume.file_name
    removed_copy = _delete_resume_record(db, resume, settings)
    db.add(
        AuditLog(
            actor=current_user.email,
            action="delete_resume",
            resource_type="resume",
            resource_id=resume_id,
            details_json=json.dumps({"file_name": fname, "removed_uploaded_copy": removed_copy}),
        )
    )
    db.commit()
    return {"deleted": True, "resume_id": resume_id, "file_name": fname, "removed_uploaded_copy": removed_copy}


@router.delete("/sources/{source_id}")
def delete_source(
    source_id: str,
    admin_user: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    """Remove a configured storage source, its jobs, and indexed records (original folders untouched)."""
    src = db.get(StorageSource, source_id)
    if src is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Storage source not found")
    settings = get_settings()
    src_name = src.name
    resumes = db.execute(select(ResumeRecord).where(ResumeRecord.source_id == source_id)).scalars().all()
    for r in resumes:
        _delete_resume_record(db, r, settings)
    db.execute(delete(IngestionJob).where(IngestionJob.source_id == source_id))
    db.delete(src)
    db.add(
        AuditLog(
            actor=admin_user.email,
            action="delete_storage_source",
            resource_type="storage_source",
            resource_id=source_id,
            details_json=json.dumps({"name": src_name, "resumes_removed": len(resumes)}),
        )
    )
    db.commit()
    return {"deleted": True, "source_id": source_id, "resumes_removed": len(resumes)}


@router.get("/resumes/{resume_id}/preview")
def preview_resume(
    resume_id: str,
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    resume = db.get(ResumeRecord, resume_id)
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found")
    cand = (
        db.execute(select(CandidateProfileRecord).where(CandidateProfileRecord.resume_id == resume_id))
        .scalars()
        .first()
    )
    chunks = (
        db.execute(
            select(ResumeChunkRecord)
            .where(ResumeChunkRecord.resume_id == resume_id)
            .order_by(ResumeChunkRecord.chunk_index.asc())
        )
        .scalars()
        .all()
    )
    pages_map: dict[int, list[str]] = {}
    for ch in chunks:
        pages_map.setdefault(ch.page_number, []).append(ch.content)

    return {
        "resume": {
            "id": resume.id,
            "file_name": resume.file_name,
            "mime_type": resume.mime_type,
            "source_uri": resume.source_uri,
            "file_hash": resume.file_hash,
            "status": resume.status,
            "created_at": resume.created_at.isoformat(),
        },
        "candidate_id": cand.id if cand else None,
        "candidate_name": cand.full_name if cand else None,
        "pages": [
            {"page_number": p_num, "text": "\n\n".join(texts)}
            for p_num, texts in sorted(pages_map.items())
        ],
        "chunks": [
            {
                "id": ch.id,
                "chunk_index": ch.chunk_index,
                "page_number": ch.page_number,
                "section": ch.section,
                "content": ch.content,
            }
            for ch in chunks
        ],
    }


@router.post("/resumes/upload")
def upload_resume(
    payload: UploadResumeRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    """Ingest an uploaded PDF/DOCX/TXT resume into storage, extraction, and RAG index."""
    if "\x00" in payload.file_name or "/" in payload.file_name or "\\" in payload.file_name or ".." in payload.file_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: path separators or traversal characters are forbidden.",
        )
    suffix = Path(payload.file_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    settings = get_settings()
    if len(payload.content_base64) > (settings.max_resume_file_bytes * 4) // 3 + 64:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded payload exceeds maximum file size limit.",
        )
    try:
        raw_bytes = base64.b64decode(payload.content_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid base64 payload") from exc

    if not raw_bytes or len(raw_bytes) > settings.max_resume_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Resume size must be between 1 byte and {settings.max_resume_file_bytes} bytes.",
        )

    settings.ensure_directories()
    safe_name = Path(payload.file_name).name
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    storage_root = settings.resume_storage_dir.resolve()
    target_path = (storage_root / f"{file_hash[:12]}_{safe_name}").resolve()
    if not target_path.is_relative_to(storage_root):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Resolved path escapes storage directory.")
    target_path.write_bytes(raw_bytes)

    src = (
        db.execute(select(StorageSource).where(StorageSource.name == payload.source_name))
        .scalars()
        .first()
    )
    if src is None:
        src = StorageSource(
            name=payload.source_name,
            source_type="local",
            location_uri=str(storage_root),
        )
        db.add(src)
        db.flush()

    resume, outcome = _ingest_single_file(
        db,
        source_id=src.id,
        source_uri=str(target_path),
        file_name=safe_name,
        data=raw_bytes,
    )
    job = IngestionJob(
        source_id=src.id,
        status="completed",
        total_discovered=1,
        processed_count=1 if outcome == "indexed" else 0,
        failed_count=0,
    )
    db.add(job)
    db.add(
        AuditLog(
            actor=current_user.email,
            action="upload_resume",
            resource_type="resume",
            resource_id=resume.id,
            details_json=json.dumps({"file_name": safe_name, "outcome": outcome}),
        )
    )
    db.commit()
    return {"resume_id": resume.id, "file_name": resume.file_name, "outcome": outcome, "job_id": job.id}


@router.get("/ingestion/jobs")
def list_ingestion_jobs(
    _user: UserRecord = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.execute(select(IngestionJob).order_by(IngestionJob.created_at.desc()).limit(50)).scalars().all()
    src_names = {
        s.id: s.name
        for s in db.execute(select(StorageSource)).scalars().all()
    }
    return {
        "items": [
            {
                "id": j.id,
                "source_id": j.source_id,
                "source_name": src_names.get(j.source_id, j.source_id),
                "status": j.status,
                "total_discovered": j.total_discovered,
                "processed_count": j.processed_count,
                "failed_count": j.failed_count,
                "created_at": j.created_at.isoformat(),
            }
            for j in rows
        ]
    }


def _iter_gdrive_folder_files(folder_uri: str):
    """Recursively list and download files from a Google Drive folder using configured credentials."""
    from resume_agent import GDOC, SUPPORTED_MIME_TYPES, build_drive_client, normalize_folder_id

    drive = build_drive_client()
    root_id = normalize_folder_id(folder_uri) or os.environ.get("DRIVE_FOLDER_ID", "").strip()
    if not root_id:
        raise DocumentProcessingError("Google Drive folder ID is empty.")

    queue = [normalize_folder_id(root_id)]
    visited: set[str] = set()
    allowed_mimes = set(SUPPORTED_MIME_TYPES) | {"text/plain", "application/msword", "application/rtf"}

    while queue:
        fid = queue.pop(0)
        if fid in visited:
            continue
        visited.add(fid)
        token = None
        while True:
            resp = drive.files().list(
                q=f"'{fid}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,mimeType)",
                pageSize=200,
                pageToken=token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ).execute()
            for item in resp.get("files", []):
                mime = item.get("mimeType", "")
                name = item.get("name", "resume")
                if mime == "application/vnd.google-apps.folder":
                    queue.append(item["id"])
                    continue
                if mime in allowed_mimes or Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
                    if mime == GDOC:
                        raw = drive.files().export_media(fileId=item["id"], mimeType="text/plain").execute()
                        dl_name = f"{Path(name).stem}.txt"
                    else:
                        raw = drive.files().get_media(fileId=item["id"]).execute()
                        dl_name = name
                    yield f"gdrive://{item['id']}/{dl_name}", dl_name, raw
            token = resp.get("nextPageToken")
            if not token:
                break


@router.post("/ingestion/jobs")
def start_ingestion_job(
    payload: StartIngestionRequest,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    """Scan a local, network, or Google Drive StorageSource folder and ingest all resumes."""
    src = db.get(StorageSource, payload.source_id)
    if src is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Storage source not found")

    settings = get_settings()
    job = IngestionJob(source_id=src.id, status="running")
    db.add(job)
    db.flush()

    errors_summary: list[str] = []
    skipped_count = 0

    if src.source_type in ("local", "network"):
        root = _validate_source_location(src.source_type, src.location_uri, settings)
        assert root is not None
        if not root.exists():
            job.status = "failed"
            db.commit()
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Path not found: {root}")
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and p.resolve().is_relative_to(root)
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        raw_items = []
        for path in files:
            if path.stat().st_size > settings.max_resume_file_bytes:
                job.failed_count += 1
                errors_summary.append(f"{path.name}: exceeds max file size")
                continue
            try:
                raw_items.append((str(path), path.name, path.read_bytes()))
            except Exception as exc:
                job.failed_count += 1
                errors_summary.append(f"{path.name}: {exc}")
        job.total_discovered = len(files)
    else:
        try:
            raw_items = list(_iter_gdrive_folder_files(src.location_uri))
        except Exception as exc:
            job.status = "failed"
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Google Drive scan failed: {exc}",
            ) from exc
        job.total_discovered = len(raw_items)

    # Pre-filter duplicates cleanly via one batched hash lookup before spawning workers
    to_process: list[tuple[str, str, bytes, str, Optional[ResumeRecord]]] = []
    if raw_items:
        hashed_items = [(uri, fname, raw_b, hashlib.sha256(raw_b).hexdigest()) for uri, fname, raw_b in raw_items]
        hashes = [h[3] for h in hashed_items]
        existing_rows = (
            db.execute(
                select(ResumeRecord).where(
                    ResumeRecord.source_id == src.id,
                    ResumeRecord.file_hash.in_(hashes),
                )
            )
            .scalars()
            .all()
        )
        existing_by_hash = {r.file_hash: r for r in existing_rows}
        existing_ids = [r.id for r in existing_rows]
        populated_cand_resumes: set[str] = set()
        if existing_ids and not payload.reprocess_existing:
            populated_cand_resumes = {
                cid
                for cid in db.execute(
                    select(CandidateProfileRecord.resume_id).where(
                        CandidateProfileRecord.resume_id.in_(existing_ids),
                        CandidateProfileRecord.total_full_time_years > 0,
                    )
                )
                .scalars()
                .all()
                if cid is not None
            }

        for uri, fname, raw_b, fhash in hashed_items:
            ex = existing_by_hash.get(fhash)
            if ex is not None and not payload.reprocess_existing and ex.id in populated_cand_resumes:
                skipped_count += 1
                job.processed_count += 1
                continue
            to_process.append((uri, fname, raw_b, fhash, ex))

    if to_process:
        workers = min(_worker_pool_size(settings), len(to_process))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                (
                    uri,
                    fname,
                    ex,
                    pool.submit(
                        _prepare_resume_payload,
                        file_name=fname,
                        data=raw_b,
                        settings=settings,
                        force_reextract=payload.reprocess_existing,
                        existing_hash=fhash,
                    ),
                )
                for uri, fname, raw_b, fhash, ex in to_process
            ]
            for uri, fname, ex, fut in futures:
                try:
                    prepared = fut.result()
                    with db.begin_nested():
                        _persist_prepared_resume(
                            db,
                            prepared=prepared,
                            source_id=src.id,
                            source_uri=uri,
                            settings=settings,
                            existing=ex,
                        )
                    job.processed_count += 1
                except Exception as exc:
                    logger.warning("Failed ingesting %s: %s", fname, exc)
                    job.failed_count += 1
                    errors_summary.append(f"{fname}: {exc}")

    job.status = "completed"

    db.add(
        AuditLog(
            actor=current_user.email,
            action="run_ingestion_job",
            resource_type="ingestion_job",
            resource_id=job.id,
            details_json=json.dumps(
                {
                    "discovered": job.total_discovered,
                    "processed": job.processed_count,
                    "skipped": skipped_count,
                    "failed": job.failed_count,
                    "errors": errors_summary[:10],
                }
            ),
        )
    )
    db.commit()
    return {
        "id": job.id,
        "status": job.status,
        "total_discovered": job.total_discovered,
        "processed_count": job.processed_count,
        "skipped_count": skipped_count,
        "failed_count": job.failed_count,
        "errors": errors_summary[:10],
    }


@router.post("/resumes/reextract-all")
def reextract_all_resumes(
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    """Re-run extraction and RAG indexing in parallel across stored resumes using current AI settings."""
    settings = get_settings()
    rows = db.execute(select(ResumeRecord)).scalars().all()
    updated = 0
    failed = 0
    errors: list[str] = []

    work_items: list[tuple[ResumeRecord, Optional[bytes], Optional[list[str]]]] = []
    for r in rows:
        src_path = Path(r.source_uri)
        if src_path.is_file():
            work_items.append((r, src_path.read_bytes(), None))
        else:
            chunks = (
                db.execute(
                    select(ResumeChunkRecord)
                    .where(ResumeChunkRecord.resume_id == r.id)
                    .order_by(ResumeChunkRecord.chunk_index.asc())
                )
                .scalars()
                .all()
            )
            if not chunks:
                failed += 1
                errors.append(f"{r.file_name}: source file unavailable")
                continue
            work_items.append((r, None, [ch.content for ch in chunks]))

    if work_items:
        workers = min(_worker_pool_size(settings), len(work_items))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                (
                    r,
                    pool.submit(
                        _prepare_resume_payload,
                        file_name=r.file_name,
                        data=raw_bytes,
                        settings=settings,
                        force_reextract=True,
                        fallback_pages=fb_pages,
                        existing_hash=r.file_hash,
                        existing_mime=r.mime_type,
                    ),
                )
                for r, raw_bytes, fb_pages in work_items
            ]
            for r, fut in futures:
                try:
                    prepared = fut.result()
                    with db.begin_nested():
                        _persist_prepared_resume(
                            db,
                            prepared=prepared,
                            source_id=r.source_id,
                            source_uri=r.source_uri,
                            settings=settings,
                            existing=r,
                        )
                    updated += 1
                except Exception as exc:
                    failed += 1
                    errors.append(f"{r.file_name}: {exc}")

    db.add(
        AuditLog(
            actor=current_user.email,
            action="reextract_all_resumes",
            resource_type="resume",
            details_json=json.dumps({"updated": updated, "failed": failed}),
        )
    )
    db.commit()
    return {"updated": updated, "failed": failed, "errors": errors[:10]}


@router.post("/ingestion/jobs/{job_id}/pause")
def pause_ingestion_job(
    job_id: str,
    _user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    job = db.get(IngestionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found")
    job.status = "paused"
    db.commit()
    return {"id": job.id, "status": job.status}


@router.post("/ingestion/jobs/{job_id}/resume")
def resume_ingestion_job(
    job_id: str,
    _user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    job = db.get(IngestionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found")
    job.status = "completed" if job.processed_count >= job.total_discovered else "running"
    db.commit()
    return {"id": job.id, "status": job.status}


@router.post("/ingestion/jobs/{job_id}/retry")
def retry_ingestion_job(
    job_id: str,
    current_user: UserRecord = Depends(require_roles("admin", "recruiter")),
    db: Session = Depends(get_db),
) -> dict:
    job = db.get(IngestionJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found")
    return start_ingestion_job(StartIngestionRequest(source_id=job.source_id), current_user=current_user, db=db)

