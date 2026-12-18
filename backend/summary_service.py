"""Structured document summarization service with hierarchical long-document support and caching."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.config import Settings
from backend.gemini_service import GeminiService
from backend.knowledge_store import KnowledgeStore
from backend.rag_service import chunk_text

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_INSTRUCTION = """You are Maya, a helpful AI document assistant.
Generate a clear, accurate, structured summary using ONLY the provided document text.
Strict rules:
- Use ONLY facts explicitly present in the provided document text.
- Never invent dates, numbers, names, findings, or conclusions not in the document.
- If a section (such as Important Dates or Numbers) has no information in the document, explicitly write "None mentioned in this document."
- Write in clear, simple English using Markdown headings."""

FINAL_SUMMARY_FORMAT_PROMPT = """Create a structured summary of the document "{file_name}" using ONLY the source text below.

Use these exact 6 Markdown sections in order:
## 1. Overview
## 2. Main Topics
## 3. Important Points
## 4. Key Findings
## 5. Important Dates or Numbers
## 6. Conclusion

Source Text:
{source_text}"""

PARTIAL_SUMMARY_PROMPT = """Summarize this section (Part {part_num} of {total_parts}) of the document "{file_name}" faithfully.
Preserve all key topics, important points, findings, dates, deadlines, numbers, and names. Do not invent any facts.

Section Text:
{section_text}"""

# Character threshold above which Maya performs hierarchical map-reduce summarization.
_DIRECT_SUMMARY_CHAR_LIMIT = 18000
_HIERARCHICAL_BLOCK_SIZE = 12000


class SummaryService:
    """Generates, caches, and regenerates structured 6-section document summaries."""

    def __init__(
        self,
        settings: Settings,
        gemini_service: GeminiService,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self._settings = settings
        self._gemini = gemini_service
        self._store = knowledge_store

    def summarize_document(
        self, doc_id: str, *, regenerate: bool = False
    ) -> dict[str, Any]:
        start = time.perf_counter()
        doc = self._store.get_full_document(doc_id)
        if doc is None:
            raise KeyError(f"Document '{doc_id}' was not found.")

        if not regenerate and doc.get("summary"):
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "id": doc["id"],
                "file_name": doc["file_name"],
                "summary": doc["summary"],
                "cached": True,
                "summary_generated_at": doc.get("summary_generated_at"),
                "model": self._settings.gemini_rag_model,
                "latency_ms": elapsed_ms,
                "hierarchical": False,
            }

        full_text = (doc.get("content") or "").strip()
        if not full_text:
            raise ValueError("This document has no extracted text to summarize.")

        file_name = doc["file_name"]
        used_hierarchical = False

        if len(full_text) <= _DIRECT_SUMMARY_CHAR_LIMIT:
            source_for_final = full_text
        else:
            used_hierarchical = True
            blocks = chunk_text(
                full_text,
                chunk_size=_HIERARCHICAL_BLOCK_SIZE,
                chunk_overlap=300,
            )
            partial_summaries: list[str] = []
            for idx, block in enumerate(blocks, start=1):
                part_prompt = PARTIAL_SUMMARY_PROMPT.format(
                    part_num=idx,
                    total_parts=len(blocks),
                    file_name=file_name,
                    section_text=block,
                )
                partial = self._gemini.generate_fast_text(
                    part_prompt,
                    model=self._settings.gemini_rag_model,
                    system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
                    max_output_tokens=1024,
                )
                partial_summaries.append(f"### Part {idx}\n{partial}")
            source_for_final = "\n\n".join(partial_summaries)

        final_prompt = FINAL_SUMMARY_FORMAT_PROMPT.format(
            file_name=file_name,
            source_text=source_for_final,
        )
        summary_text = self._gemini.generate_fast_text(
            final_prompt,
            model=self._settings.gemini_rag_model,
            system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
            max_output_tokens=self._settings.gemini_rag_max_output_tokens,
        )

        saved_meta = self._store.save_summary(doc_id, summary_text)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "SUMMARY doc_id=%s file=%s hierarchical=%s regenerate=%s elapsed=%.1fms",
            doc_id,
            file_name,
            used_hierarchical,
            regenerate,
            elapsed_ms,
        )

        return {
            "id": doc["id"],
            "file_name": file_name,
            "summary": summary_text,
            "cached": False,
            "summary_generated_at": saved_meta["summary_generated_at"],
            "model": self._settings.gemini_rag_model,
            "latency_ms": elapsed_ms,
            "hierarchical": used_hierarchical,
        }
