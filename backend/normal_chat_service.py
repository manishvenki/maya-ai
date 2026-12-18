"""Flow A: Direct Normal Gemini Chat service (zero embeddings, zero RAG overhead)."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from backend.chat_router import IntentDecision
from backend.config import Settings
from backend.gemini_service import GeminiService
from backend.knowledge_store import KnowledgeStore

logger = logging.getLogger(__name__)

_LOCAL_GREETINGS = {
    "hi": "Hi! How can I help you today?",
    "hello": "Hello! How can I help you today?",
    "hey": "Hey! What would you like to work on today?",
    "thanks": "You're welcome! Let me know if you need anything else.",
    "thank you": "You're welcome! Let me know if you need anything else.",
    "good morning": "Good morning! How can I help you today?",
    "good afternoon": "Good afternoon! How can I help you today?",
    "good evening": "Good evening! How can I help you today?",
    "how are you": "I'm doing great and ready to help! What are you working on?",
}


def _match_local_greeting(message: str) -> str | None:
    normalized = message.strip().lower().rstrip("!?., ")
    return _LOCAL_GREETINGS.get(normalized)


class NormalChatService:
    """Handles ordinary chat directly with Gemini without touching embeddings or vector search."""

    def __init__(
        self,
        settings: Settings,
        gemini_service: GeminiService,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self._settings = settings
        self._gemini = gemini_service
        self._store = knowledge_store

    def answer(
        self,
        message: str,
        *,
        decision: IntentDecision,
        request_start: float,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        stats = self._store.stats()
        gemini_start = time.perf_counter()

        local_reply = (
            _match_local_greeting(cleaned)
            if (
                self._settings.enable_local_greeting_fastpath
                and decision.is_simple_greeting
            )
            else None
        )
        if local_reply is not None:
            reply_text = local_reply
            model_used = "local_greeting_fastpath"
        else:
            reply_text = self._gemini.generate_normal_chat(cleaned, history=history)
            model_used = self._settings.gemini_fast_model

        gemini_ms = round((time.perf_counter() - gemini_start) * 1000, 2)
        total_ms = round((time.perf_counter() - request_start) * 1000, 2)

        timings = {
            "intent_classification_ms": decision.classification_ms,
            "embedding_ms": 0.0,
            "embedding_cache_hit": False,
            "vector_retrieval_ms": 0.0,
            "context_preparation_ms": 0.0,
            "gemini_ttft_ms": gemini_ms,
            "gemini_response_ms": gemini_ms,
            "total_ms": total_ms,
        }
        logger.info(
            "CHAT [normal_chat] reason=%s model=%s intent=%.2fms gemini=%.1fms total=%.1fms",
            decision.reason,
            model_used,
            decision.classification_ms,
            gemini_ms,
            total_ms,
        )

        return {
            "question": cleaned,
            "answer": reply_text,
            "route": "normal_chat",
            "mode_label": "Gemini Chat",
            "route_reason": decision.reason,
            "retrieved_chunks": [],
            "sources": [],
            "relevant_results": 0,
            "total_entries": stats["total_entries"],
            "total_chunks": stats["total_chunks"],
            "model": model_used,
            "embedding_model": self._settings.gemini_embedding_model,
            "retrieval_method": "none (direct_gemini_chat)",
            "retrieval_performed": False,
            "timings": timings,
        }

    def stream_events(
        self,
        message: str,
        *,
        decision: IntentDecision,
        request_start: float,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield SSE `(event_name, payload)` tuples for streaming Normal Chat."""
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        stats = self._store.stats()
        local_reply = (
            _match_local_greeting(cleaned)
            if (
                self._settings.enable_local_greeting_fastpath
                and decision.is_simple_greeting
            )
            else None
        )
        model_used = (
            "local_greeting_fastpath"
            if local_reply is not None
            else self._settings.gemini_fast_model
        )

        yield (
            "meta",
            {
                "question": cleaned,
                "route": "normal_chat",
                "mode_label": "Gemini Chat",
                "route_reason": decision.reason,
                "model": model_used,
                "retrieved_chunks": [],
                "relevant_results": 0,
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
                "retrieval_performed": False,
                "timings": {
                    "intent_classification_ms": decision.classification_ms,
                    "embedding_ms": 0.0,
                    "vector_retrieval_ms": 0.0,
                    "context_preparation_ms": 0.0,
                },
            },
        )

        gemini_start = time.perf_counter()
        ttft_ms: float | None = None
        collected: list[str] = []

        if local_reply is not None:
            ttft_ms = round((time.perf_counter() - gemini_start) * 1000, 2)
            collected.append(local_reply)
            yield ("delta", {"text": local_reply})
        else:
            for chunk_text in self._gemini.stream_normal_chat(cleaned, history=history):
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - gemini_start) * 1000, 2)
                collected.append(chunk_text)
                yield ("delta", {"text": chunk_text})

        gemini_ms = round((time.perf_counter() - gemini_start) * 1000, 2)
        total_ms = round((time.perf_counter() - request_start) * 1000, 2)
        timings = {
            "intent_classification_ms": decision.classification_ms,
            "embedding_ms": 0.0,
            "embedding_cache_hit": False,
            "vector_retrieval_ms": 0.0,
            "context_preparation_ms": 0.0,
            "gemini_ttft_ms": ttft_ms if ttft_ms is not None else gemini_ms,
            "gemini_response_ms": gemini_ms,
            "total_ms": total_ms,
        }
        logger.info(
            "CHAT_STREAM [normal_chat] reason=%s model=%s intent=%.2fms ttft=%.1fms gemini=%.1fms total=%.1fms",
            decision.reason,
            model_used,
            decision.classification_ms,
            timings["gemini_ttft_ms"],
            gemini_ms,
            total_ms,
        )

        yield (
            "done",
            {
                "answer": "".join(collected).strip(),
                "route": "normal_chat",
                "mode_label": "Gemini Chat",
                "model": model_used,
                "retrieved_chunks": [],
                "relevant_results": 0,
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
                "retrieval_performed": False,
                "timings": timings,
            },
        )
