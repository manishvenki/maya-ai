"""Lightweight deterministic intent router separating Normal Chat and Document RAG."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal

from backend.config import Settings
from backend.knowledge_store import KnowledgeStore

RouteType = Literal["normal_chat", "document_rag"]

_GREETING_PATTERNS = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|yo+|hola|namaste|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|"
    r"what'?s\s+up|sup|"
    r"thanks?(?:\s+you)?|thank\s+you|thx|ok(?:ay)?|cool|great|bye|goodbye|see\s+ya"
    r")\s*[!?.]*\s*$",
    re.IGNORECASE,
)

# Explicit references to documents, uploaded files, notes, or the local knowledge base.
_EXPLICIT_DOC_PHRASES = re.compile(
    r"\b(?:"
    r"my\s+(?:uploaded\s+)?(?:pdf|pdfs|doc|docs|document|documents|file|files|notes?|knowledge(?:\s+base)?|entries|profile|portfolio|resume|cv|background|projects?|skills?|education)|"
    r"the\s+(?:uploaded\s+)?(?:pdf|pdfs|document|documents|file|files|knowledge\s+base|provided\s+(?:knowledge|document|documents|context|text|notes?))|"
    r"this\s+(?:pdf|document|file|knowledge\s+base)|"
    r"these\s+(?:two\s+)?(?:uploaded\s+)?(?:pdfs|documents|files)|"
    r"uploaded\s+(?:pdf|pdfs|document|documents|file|files)|"
    r"in\s+(?:my|the)\s+(?:files?|docs?|documents?|pdfs?|notes?|knowledge\s+base)|"
    r"from\s+(?:my|the)\s+(?:files?|docs?|documents?|pdfs?|notes?|knowledge\s+base)|"
    r"(?:based\s+on|according\s+to|using)\s+(?:my|the)\s+(?:files?|docs?|documents?|pdfs?|notes?|knowledge(?:\s+base)?|provided\s+knowledge)|"
    r"saved\s+(?:knowledge|entries|documents?|notes?)|"
    r"knowledge\s+base|personal\s+knowledge|"
    r"who\s+am\s+i|who\s+i\s*m|who\s+im\b|about\s+me\b|manish(?:\s+v)?\b"
    r")\b",
    re.IGNORECASE,
)

# Document-action verbs combined with a document/file/chapter/findings noun anywhere in the prompt.
_DOC_ACTION_AND_NOUN = re.compile(
    r"\b(?:summarize|summarise|explain|compare|extract|find|search|lookup|quote|cite|check|list|what\s+(?:does|are))\b"
    r".{0,80}\b(?:pdf|pdfs|docx|document|documents|doc|docs|file|files|notes?|chapter|section|page|findings|deadline|important\s+dates|knowledge\s+base|uploaded)\b",
    re.IGNORECASE,
)

# Generic single-word tech terms that should NEVER trigger RAG on their own.
_GENERIC_TECH_WORDS = {
    "python",
    "javascript",
    "typescript",
    "react",
    "angular",
    "node",
    "express",
    "fastapi",
    "docker",
    "kubernetes",
    "sql",
    "postgres",
    "postgresql",
    "mongodb",
    "azure",
    "git",
    "github",
    "html",
    "css",
    "gemini",
    "rag",
    "api",
    "notes",
    "overview",
    "summary",
    "test",
    "project",
    "personal",
    "knowledge",
    "profile",
}


@dataclass(frozen=True)
class IntentDecision:
    route: RouteType
    mode_label: str
    reason: str
    is_simple_greeting: bool
    classification_ms: float


class ChatRouter:
    """Routes ordinary chat directly to Gemini and document-grounded queries to RAG."""

    def __init__(self, settings: Settings, knowledge_store: KnowledgeStore) -> None:
        self._settings = settings
        self._store = knowledge_store

    def route(
        self,
        message: str,
        *,
        forced_mode: str | None = None,
        selected_document_ids: list[str] | None = None,
    ) -> IntentDecision:
        start = time.perf_counter()
        cleaned = message.strip()

        if forced_mode == "normal_chat":
            return IntentDecision(
                route="normal_chat",
                mode_label="Gemini Chat",
                reason="explicit_user_override",
                is_simple_greeting=bool(_GREETING_PATTERNS.match(cleaned)),
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )
        if forced_mode == "document_rag":
            return IntentDecision(
                route="document_rag",
                mode_label="Document Q&A",
                reason="explicit_user_override",
                is_simple_greeting=False,
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        # 1. Simple greetings and casual acknowledgements NEVER trigger RAG.
        if _GREETING_PATTERNS.match(cleaned):
            return IntentDecision(
                route="normal_chat",
                mode_label="Gemini Chat",
                reason="simple_greeting",
                is_simple_greeting=True,
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        # 2. If the user explicitly selected one or more documents in Maya's library, use Document Q&A.
        if selected_document_ids:
            return IntentDecision(
                route="document_rag",
                mode_label="Document Q&A",
                reason="selected_documents_scope",
                is_simple_greeting=False,
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        # 3. Explicit document / file / knowledge-base / personal-profile references.
        if _EXPLICIT_DOC_PHRASES.search(cleaned):
            return IntentDecision(
                route="document_rag",
                mode_label="Document Q&A",
                reason="explicit_document_or_knowledge_reference",
                is_simple_greeting=False,
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        if _DOC_ACTION_AND_NOUN.search(cleaned):
            return IntentDecision(
                route="document_rag",
                mode_label="Document Q&A",
                reason="document_action_request",
                is_simple_greeting=False,
                classification_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        # 4. Direct mention of a specific uploaded/custom document title in Maya's library.
        lower_msg = cleaned.lower()
        for title in self._store.list_custom_titles():
            candidate = re.sub(
                r"^(?:project|doc|document|notes?)\s+",
                "",
                title.strip(),
                flags=re.IGNORECASE,
            ).strip()
            candidate_lower = candidate.lower()
            if (
                len(candidate_lower) >= 4
                and candidate_lower not in _GENERIC_TECH_WORDS
                and candidate_lower in lower_msg
            ):
                return IntentDecision(
                    route="document_rag",
                    mode_label="Document Q&A",
                    reason=f"matched_document_title:{candidate}",
                    is_simple_greeting=False,
                    classification_ms=round((time.perf_counter() - start) * 1000, 3),
                )

        # 5. Default: Normal Chat direct to Gemini API (no embeddings or vector search).
        return IntentDecision(
            route="normal_chat",
            mode_label="Gemini Chat",
            reason="default_normal_chat",
            is_simple_greeting=False,
            classification_ms=round((time.perf_counter() - start) * 1000, 3),
        )
