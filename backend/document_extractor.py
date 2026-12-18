"""Secure file validation and text extraction for PDF, DOCX, and TXT documents."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentExtractionError(ValueError):
    """Raised when an uploaded document fails validation or text extraction."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedDocument:
    file_name: str
    file_type: str
    file_size: int
    content_hash: str
    full_text: str
    page_count: int | None
    sections: list[dict[str, Any]]


def sanitize_filename(raw_name: str | None) -> str:
    """Strip path components and unsafe characters while preserving readable names."""
    base = Path(raw_name or "document.txt").name.strip()
    if not base:
        base = "document.txt"
    stem = Path(base).stem
    suffix = Path(base).suffix.lower()

    clean_stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" ._")
    if not clean_stem:
        clean_stem = "document"
    clean_stem = clean_stem[:100]
    return f"{clean_stem}{suffix}"


def _extract_pdf(file_bytes: bytes) -> tuple[list[dict[str, Any]], int]:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise DocumentExtractionError(
                    "This PDF is password-protected and cannot be read.",
                    status_code=422,
                ) from exc

        sections: list[dict[str, Any]] = []
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            text = re.sub(r"\r\n?", "\n", text)
            if text:
                sections.append(
                    {
                        "page_number": idx,
                        "section": f"Page {idx}",
                        "text": text,
                    }
                )

        if not sections:
            raise DocumentExtractionError(
                "No readable text was found in this PDF. Scanned image-only PDFs are not supported without OCR.",
                status_code=422,
            )
        return sections, page_count
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unable to read this PDF file: {exc}",
            status_code=422,
        ) from exc


def _extract_docx(file_bytes: bytes) -> tuple[list[dict[str, Any]], None]:
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unable to read this DOCX file. Make sure it is a valid .docx document ({exc}).",
            status_code=422,
        ) from exc

    sections: list[dict[str, Any]] = []
    current_heading = "Document"
    current_lines: list[str] = []

    def flush_section() -> None:
        nonlocal current_lines
        body = "\n".join(line for line in current_lines if line).strip()
        if body:
            sections.append(
                {
                    "page_number": None,
                    "section": current_heading,
                    "text": body,
                }
            )
        current_lines = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (getattr(para.style, "name", "") or "").lower()
        if style_name.startswith("heading") or style_name == "title":
            flush_section()
            current_heading = text[:100]
            current_lines.append(text)
        else:
            current_lines.append(text)

    flush_section()

    # Extract tables if present so structured data in DOCX files is searchable too.
    table_lines: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                table_lines.append(row_text)
    if table_lines:
        sections.append(
            {
                "page_number": None,
                "section": "Tables",
                "text": "\n".join(table_lines),
            }
        )

    if not sections:
        raise DocumentExtractionError(
            "No readable text was found in this DOCX file.",
            status_code=422,
        )
    return sections, None


def _extract_txt(file_bytes: bytes) -> tuple[list[dict[str, Any]], None]:
    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise DocumentExtractionError(
            "Unable to decode this text file. Save it as UTF-8 and try again.",
            status_code=422,
        )

    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        raise DocumentExtractionError(
            "This text file is empty.",
            status_code=422,
        )

    return [{"page_number": None, "section": "Document", "text": cleaned}], None


def extract_document(
    raw_filename: str | None,
    file_bytes: bytes,
    *,
    max_size_mb: int = 15,
) -> ExtractedDocument:
    """Validate and extract structured text from a PDF, DOCX, or TXT upload."""
    safe_name = sanitize_filename(raw_filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file type '{ext or 'unknown'}'. Maya supports PDF, DOCX, and TXT files.",
            status_code=400,
        )

    file_size = len(file_bytes)
    if file_size == 0:
        raise DocumentExtractionError("The uploaded file is empty.", status_code=400)

    max_bytes = max_size_mb * 1024 * 1024
    if file_size > max_bytes:
        raise DocumentExtractionError(
            f"File '{safe_name}' exceeds the maximum allowed size of {max_size_mb} MB.",
            status_code=413,
        )

    if ext == ".pdf":
        sections, page_count = _extract_pdf(file_bytes)
    elif ext == ".docx":
        sections, page_count = _extract_docx(file_bytes)
    else:
        sections, page_count = _extract_txt(file_bytes)

    full_text = "\n\n".join(sec["text"] for sec in sections).strip()
    content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()

    return ExtractedDocument(
        file_name=safe_name,
        file_type=ext.lstrip("."),
        file_size=file_size,
        content_hash=content_hash,
        full_text=full_text,
        page_count=page_count,
        sections=sections,
    )
