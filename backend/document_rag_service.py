"""Flow B: Document-Based RAG service reusing the existing KnowledgeStore, RAGService, and Gemini client."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from backend.chat_router import IntentDecision
from backend.config import Settings
from backend.gemini_service import GeminiService
from backend.knowledge_store import KnowledgeStore
from backend.rag_service import RETRIEVAL_METHOD, RAGService

logger = logging.getLogger(__name__)


def _format_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for chunk in chunks:
        sources.append(
            {
                "document_id": chunk["entry_id"],
                "file_name": chunk.get("file_name") or chunk.get("entry_title") or "Document",
                "page_number": chunk.get("page_number"),
                "section": chunk.get("section"),
                "chunk_id": chunk["chunk_id"],
                "score": chunk["score"],
                "snippet": chunk["text"][:220],
            }
        )
    return sources


class DocumentRAGService:
    """Executes semantic retrieval and grounded generation ONLY for document/KB queries."""

    def __init__(
        self,
        settings: Settings,
        gemini_service: GeminiService,
        rag_service: RAGService,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self._settings = settings
        self._gemini = gemini_service
        self._rag = rag_service
        self._store = knowledge_store

    def _prepare_retrieval(
        self,
        cleaned_question: str,
        *,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[dict[str, int], list[dict[str, Any]], dict[str, Any], str | None]:
        """Run retrieval + context preparation and return `(stats, chunks, metrics, fallback_answer)`."""
        stats = self._store.stats()
        if stats["total_chunks"] == 0:
            return (
                stats,
                [],
                {
                    "embedding_ms": 0.0,
                    "embedding_cache_hit": False,
                    "vector_retrieval_ms": 0.0,
                    "context_preparation_ms": 0.0,
                    "retrieval_performed": False,
                },
                (
                    "No documents are uploaded yet. Upload a PDF, DOCX, or TXT document on the left "
                    "and ask me anything about it."
                ),
            )

        retrieval = self._rag.retrieve_with_metrics(
            cleaned_question, document_ids=document_ids
        )
        chunks = retrieval["chunks"]

        prep_start = time.perf_counter()
        fallback: str | None = None
        if not chunks:
            fallback = (
                "I could not find that information in the selected documents."
                if document_ids
                else "I could not find relevant information for that question in your uploaded documents."
            )
        else:
            self._gemini.build_rag_prompt(cleaned_question, chunks, history=history)
        context_prep_ms = round((time.perf_counter() - prep_start) * 1000, 3)

        metrics = {
            "embedding_ms": retrieval["embedding_ms"],
            "embedding_cache_hit": retrieval["embedding_cache_hit"],
            "vector_retrieval_ms": retrieval["vector_retrieval_ms"],
            "context_preparation_ms": context_prep_ms,
            "retrieval_performed": True,
        }
        return stats, chunks, metrics, fallback

    def answer(
        self,
        question: str,
        *,
        decision: IntentDecision,
        request_start: float,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        stats, retrieved_chunks, r_metrics, fallback = self._prepare_retrieval(
            cleaned, document_ids=document_ids, history=history
        )
        sources = _format_sources(retrieved_chunks)

        gemini_ms = 0.0
        if fallback is not None:
            answer_text = fallback
        else:
            gemini_start = time.perf_counter()
            answer_text = self._gemini.generate_rag_answer(
                cleaned, retrieved_chunks, history=history
            )
            gemini_ms = round((time.perf_counter() - gemini_start) * 1000, 2)

        total_ms = round((time.perf_counter() - request_start) * 1000, 2)
        timings = {
            "intent_classification_ms": decision.classification_ms,
            "embedding_ms": r_metrics["embedding_ms"],
            "embedding_cache_hit": r_metrics["embedding_cache_hit"],
            "vector_retrieval_ms": r_metrics["vector_retrieval_ms"],
            "context_preparation_ms": r_metrics["context_preparation_ms"],
            "gemini_ttft_ms": gemini_ms,
            "gemini_response_ms": gemini_ms,
            "total_ms": total_ms,
        }
        logger.info(
            "CHAT [document_rag] reason=%s docs=%s model=%s chunks=%d intent=%.2fms embed=%.1fms(cache=%s) "
            "retrieve=%.2fms prep=%.2fms gemini=%.1fms total=%.1fms",
            decision.reason,
            document_ids or "all",
            self._settings.gemini_rag_model,
            len(retrieved_chunks),
            decision.classification_ms,
            r_metrics["embedding_ms"],
            r_metrics["embedding_cache_hit"],
            r_metrics["vector_retrieval_ms"],
            r_metrics["context_preparation_ms"],
            gemini_ms,
            total_ms,
        )

        return {
            "question": cleaned,
            "answer": answer_text,
            "route": "document_rag",
            "mode_label": "Document Q&A",
            "route_reason": decision.reason,
            "retrieved_chunks": retrieved_chunks,
            "sources": sources,
            "relevant_results": len(retrieved_chunks),
            "total_entries": stats["total_entries"],
            "total_chunks": stats["total_chunks"],
            "model": self._settings.gemini_rag_model,
            "embedding_model": self._settings.gemini_embedding_model,
            "retrieval_method": RETRIEVAL_METHOD,
            "retrieval_performed": r_metrics["retrieval_performed"],
            "timings": timings,
        }

    def stream_events(
        self,
        question: str,
        *,
        decision: IntentDecision,
        request_start: float,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield SSE `(event_name, payload)` tuples for streaming Document Q&A."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        stats, retrieved_chunks, r_metrics, fallback = self._prepare_retrieval(
            cleaned, document_ids=document_ids, history=history
        )
        sources = _format_sources(retrieved_chunks)

        yield (
            "meta",
            {
                "question": cleaned,
                "route": "document_rag",
                "mode_label": "Document Q&A",
                "route_reason": decision.reason,
                "model": self._settings.gemini_rag_model,
                "retrieved_chunks": retrieved_chunks,
                "sources": sources,
                "relevant_results": len(retrieved_chunks),
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
                "retrieval_performed": r_metrics["retrieval_performed"],
                "timings": {
                    "intent_classification_ms": decision.classification_ms,
                    "embedding_ms": r_metrics["embedding_ms"],
                    "embedding_cache_hit": r_metrics["embedding_cache_hit"],
                    "vector_retrieval_ms": r_metrics["vector_retrieval_ms"],
                    "context_preparation_ms": r_metrics["context_preparation_ms"],
                },
            },
        )

        gemini_start = time.perf_counter()
        ttft_ms: float | None = None
        collected: list[str] = []

        if fallback is not None:
            ttft_ms = 0.0
            collected.append(fallback)
            yield ("delta", {"text": fallback})
            gemini_ms = 0.0
        else:
            for chunk_text in self._gemini.stream_rag_answer(
                cleaned, retrieved_chunks, history=history
            ):
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - gemini_start) * 1000, 2)
                collected.append(chunk_text)
                yield ("delta", {"text": chunk_text})
            gemini_ms = round((time.perf_counter() - gemini_start) * 1000, 2)

        total_ms = round((time.perf_counter() - request_start) * 1000, 2)
        timings = {
            "intent_classification_ms": decision.classification_ms,
            "embedding_ms": r_metrics["embedding_ms"],
            "embedding_cache_hit": r_metrics["embedding_cache_hit"],
            "vector_retrieval_ms": r_metrics["vector_retrieval_ms"],
            "context_preparation_ms": r_metrics["context_preparation_ms"],
            "gemini_ttft_ms": ttft_ms if ttft_ms is not None else gemini_ms,
            "gemini_response_ms": gemini_ms,
            "total_ms": total_ms,
        }
        logger.info(
            "CHAT_STREAM [document_rag] reason=%s docs=%s model=%s chunks=%d intent=%.2fms embed=%.1fms(cache=%s) "
            "retrieve=%.2fms prep=%.2fms ttft=%.1fms gemini=%.1fms total=%.1fms",
            decision.reason,
            document_ids or "all",
            self._settings.gemini_rag_model,
            len(retrieved_chunks),
            decision.classification_ms,
            r_metrics["embedding_ms"],
            r_metrics["embedding_cache_hit"],
            r_metrics["vector_retrieval_ms"],
            r_metrics["context_preparation_ms"],
            timings["gemini_ttft_ms"],
            gemini_ms,
            total_ms,
        )

        yield (
            "done",
            {
                "answer": "".join(collected).strip(),
                "route": "document_rag",
                "mode_label": "Document Q&A",
                "model": self._settings.gemini_rag_model,
                "retrieved_chunks": retrieved_chunks,
                "sources": sources,
                "relevant_results": len(retrieved_chunks),
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
                "retrieval_performed": r_metrics["retrieval_performed"],
                "timings": timings,
            },
        )
