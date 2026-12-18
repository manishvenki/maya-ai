"""Gemini API client wrapper using the official Google GenAI Python SDK."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from backend.ai_provider import AIProvider
from backend.config import Settings

logger = logging.getLogger(__name__)

NORMAL_CHAT_INSTRUCTION = """You are Maya, a friendly, clear, and intelligent Personal AI Knowledge Assistant.
Your responsibilities:
1. Communicate in simple, friendly, easy-to-understand English.
2. Give structured, concise answers unless the user asks for more detail.
3. Explain complex concepts step by step with practical examples.
4. For coding questions, provide clean, working code formatted in Markdown."""

BASE_SYSTEM_INSTRUCTION = """Your responsibilities:
1. Provide accurate, clear and structured answers.
2. Understand technical documents, PDFs and business knowledge.
3. When document context is provided, prioritize that information.
4. Never invent information that is missing from the provided documents.
5. If information cannot be found, clearly say so.
6. Explain technical concepts with practical examples.
7. Keep answers concise but useful.
8. For coding questions, provide working code and explain implementation steps.

For document-based questions, distinguish between information found in the documents and general knowledge."""

RAG_GROUNDING_INSTRUCTION = (
    """You are Maya, a friendly and accurate Personal AI Knowledge Assistant.
"""
    + BASE_SYSTEM_INSTRUCTION
    + """

Strict document-grounding rules for Maya:
- Answer ONLY using the retrieved document excerpts supplied in the user prompt.
- Include clear source citations (document name and page/section when provided, e.g., `[Report.pdf, Page 2]`).
- Never claim information came from a document unless it appears in the retrieved excerpts.
- Never invent or assume facts missing from the retrieved documents.
- If the retrieved excerpts do not contain the requested answer, clearly and politely state that the information is not available in the uploaded documents.
- Write in clear, friendly, well-structured Markdown."""
)


COLLABORATION_SECTIONS = (
    "Communication Preferences",
    "Preferred Development Workflow",
    "How AI Assistants Should Collaborate With Me",
)


def load_collaboration_preferences(profile_path: Path) -> str:
    """Extract communication and collaboration preferences from docs/PERSONAL_KNOWLEDGE.md."""
    if not profile_path.exists():
        return ""
    try:
        text = profile_path.read_text(encoding="utf-8")
    except OSError:
        return ""

    sections = re.split(r"(?m)^##\s+", text)
    extracted: list[str] = []
    for block in sections[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        if heading in COLLABORATION_SECTIONS:
            body = "\n".join(lines[1:]).strip()
            if body:
                extracted.append(f"### {heading}\n{body}")

    if not extracted:
        return ""
    return (
        "\n\nUser Collaboration & Communication Preferences "
        "(loaded from docs/PERSONAL_KNOWLEDGE.md — apply these to style and workflow "
        "without violating the strict RAG grounding rules above):\n"
        + "\n\n".join(extracted)
    )


class GeminiServiceError(RuntimeError):
    """Structured error raised when a Gemini API call fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _extract_interaction_text(interaction: Any) -> str:
    """Extract assistant text from a `client.interactions.create(...)` response."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    steps = getattr(interaction, "steps", None) or []
    for step in reversed(steps):
        if getattr(step, "type", None) == "model_output":
            contents = getattr(step, "content", None) or []
            parts: list[str] = []
            for item in contents:
                text = getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            if parts:
                return "\n".join(parts)

    return ""


def _classify_gemini_error(exc: Exception) -> GeminiServiceError:
    """Translate raw SDK exceptions into clean, actionable user-facing errors."""
    raw_message = str(exc)
    lower = raw_message.lower()

    if isinstance(exc, GeminiServiceError):
        return exc

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api key" in lower or "permission" in lower:
            return GeminiServiceError(
                "Gemini API authentication failed. Verify GEMINI_API_KEY in your .env file.",
                status_code=401,
            )
        if code == 404 or "not found" in lower:
            return GeminiServiceError(
                f"Gemini model not found or unavailable: {raw_message}",
                status_code=404,
            )
        if code == 429 or "quota" in lower or "rate limit" in lower:
            return GeminiServiceError(
                "Gemini API rate limit or quota exceeded. Please wait and try again.",
                status_code=429,
            )
        if code == 503 or "unavailable" in lower or "high demand" in lower:
            return GeminiServiceError(
                "Gemini API model is temporarily overloaded (503). Please retry in a moment.",
                status_code=503,
            )
        return GeminiServiceError(f"Gemini API error: {raw_message}", status_code=502)

    if "timeout" in lower or "timed out" in lower:
        return GeminiServiceError(
            "The Gemini API request timed out. Try again or lower GEMINI_THINKING_LEVEL in .env.",
            status_code=504,
        )

    if "api key" in lower or "credentials" in lower:
        return GeminiServiceError(
            "Invalid or missing GEMINI_API_KEY. Update your .env file and restart the server.",
            status_code=401,
        )

    return GeminiServiceError(
        f"Unexpected Gemini API failure ({type(exc).__name__}): {raw_message}",
        status_code=502,
    )


class GeminiService(AIProvider):
    """Handles Gemini text generation, streaming, and embeddings behind the AIProvider interface."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: genai.Client | None = None

    @property
    def provider_name(self) -> str:
        return "Google Gemini"

    def _get_client(self) -> genai.Client:
        if not self._settings.api_key_configured:
            raise GeminiServiceError(
                "GEMINI_API_KEY is missing or still set to a placeholder in .env.",
                status_code=400,
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str = BASE_SYSTEM_INSTRUCTION,
        thinking_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate text using `client.interactions.create(...)` matching AI Studio SDK code."""
        client = self._get_client()
        generation_config: dict[str, Any] = {
            "max_output_tokens": max_output_tokens
            or self._settings.gemini_max_output_tokens,
            "thinking_level": thinking_level or self._settings.gemini_thinking_level,
        }

        try:
            interaction = client.interactions.create(
                model=self._settings.gemini_model,
                input=prompt,
                system_instruction=system_instruction,
                generation_config=generation_config,
                timeout=self._settings.gemini_request_timeout_seconds,
            )
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc

        text = _extract_interaction_text(interaction)
        if not text:
            raise GeminiServiceError(
                "Gemini returned an empty response with no text output.",
                status_code=502,
            )
        return text

    def _uses_interactions_api(self, model_name: str) -> bool:
        """Models like gemini-4-hydrogen use client.interactions.create; Flash models support fast generate_content_stream."""
        lower = model_name.lower()
        return "hydrogen" in lower or "argon" in lower or "carbon" in lower or "neon" in lower

    def _build_chat_system_instruction(self) -> str:
        if not self._settings.enable_personal_knowledge:
            return NORMAL_CHAT_INSTRUCTION
        prefs = load_collaboration_preferences(self._settings.personal_knowledge_file)
        return NORMAL_CHAT_INSTRUCTION + prefs

    def _build_rag_system_instruction(self) -> str:
        """Combine strict RAG grounding rules with user collaboration preferences when enabled."""
        if not self._settings.enable_personal_knowledge:
            return RAG_GROUNDING_INSTRUCTION
        prefs = load_collaboration_preferences(self._settings.personal_knowledge_file)
        return RAG_GROUNDING_INSTRUCTION + prefs

    def stream_text(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str,
        max_output_tokens: int,
    ) -> Iterator[str]:
        """Stream text deltas using generate_content_stream (or single chunk for interactions models)."""
        client = self._get_client()

        if self._uses_interactions_api(model):
            text = self.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
            )
            yield text
            return

        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            http_options=genai_types.HttpOptions(
                timeout=int(self._settings.gemini_fast_timeout_seconds * 1000)
            ),
        )
        emitted_any = False
        try:
            stream = client.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=config,
            )
            for chunk in stream:
                piece = getattr(chunk, "text", None)
                if piece:
                    emitted_any = True
                    yield piece
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc

        if not emitted_any:
            raise GeminiServiceError(
                "Gemini returned an empty stream with no text output.",
                status_code=502,
            )

    def generate_fast_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate text with the configured fast model (reusing the single Gemini client)."""
        resolved_model = model or self._settings.gemini_fast_model
        resolved_instruction = (
            system_instruction
            if system_instruction is not None
            else self._build_chat_system_instruction()
        )
        resolved_tokens = max_output_tokens or self._settings.gemini_chat_max_output_tokens

        if self._uses_interactions_api(resolved_model):
            return self.generate_text(
                prompt=prompt,
                system_instruction=resolved_instruction,
                max_output_tokens=resolved_tokens,
            )

        client = self._get_client()
        config = genai_types.GenerateContentConfig(
            system_instruction=resolved_instruction,
            max_output_tokens=resolved_tokens,
            http_options=genai_types.HttpOptions(
                timeout=int(self._settings.gemini_fast_timeout_seconds * 1000)
            ),
        )
        try:
            response = client.models.generate_content(
                model=resolved_model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiServiceError(
                "Gemini returned an empty response with no text output.",
                status_code=502,
            )
        return text

    @staticmethod
    def _format_history(history: list[dict[str, str]] | None) -> str:
        if not history:
            return ""
        recent = history[-6:]
        lines: list[str] = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Maya"
            content = (msg.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content[:800]}")
        if not lines:
            return ""
        return "Recent Conversation History:\n" + "\n".join(lines) + "\n\n"

    def build_rag_prompt(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        *,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Build a clean grounded RAG prompt with document names and page/section citations."""
        context_blocks: list[str] = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            doc_name = (
                chunk.get("file_name")
                or chunk.get("entry_title")
                or chunk.get("entry_id", "Document")
            )
            location_parts: list[str] = []
            if chunk.get("page_number"):
                location_parts.append(f"Page {chunk['page_number']}")
            elif chunk.get("section"):
                location_parts.append(str(chunk["section"]))
            location = f" | {', '.join(location_parts)}" if location_parts else ""
            context_blocks.append(
                f"[Excerpt {idx} | Source: {doc_name}{location}]\n"
                f"{chunk['text']}"
            )

        context_text = "\n\n".join(context_blocks)
        history_block = self._format_history(history)
        return (
            f"{history_block}"
            "Retrieved Document Excerpts:\n"
            f"{context_text}\n\n"
            f"User Question:\n{question}\n\n"
            "Instructions:\n"
            "Answer the user's question strictly using the Retrieved Document Excerpts above. "
            "Cite source document names (and page/section when available). "
            "If the answer is not present in the excerpts, clearly state that it is not available in the uploaded documents."
        )

    def stream_normal_chat(
        self, message: str, *, history: list[dict[str, str]] | None = None
    ) -> Iterator[str]:
        """Stream a direct normal chat response using GEMINI_FAST_MODEL."""
        prompt = f"{self._format_history(history)}User: {message}" if history else message
        return self.stream_text(
            prompt=prompt,
            model=self._settings.gemini_fast_model,
            system_instruction=self._build_chat_system_instruction(),
            max_output_tokens=self._settings.gemini_chat_max_output_tokens,
        )

    def generate_normal_chat(
        self, message: str, *, history: list[dict[str, str]] | None = None
    ) -> str:
        """Generate a direct normal chat response using GEMINI_FAST_MODEL."""
        prompt = f"{self._format_history(history)}User: {message}" if history else message
        return self.generate_fast_text(
            prompt=prompt,
            model=self._settings.gemini_fast_model,
            system_instruction=self._build_chat_system_instruction(),
            max_output_tokens=self._settings.gemini_chat_max_output_tokens,
        )

    def stream_rag_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        *,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """Stream a grounded RAG response using GEMINI_RAG_MODEL."""
        prompt = self.build_rag_prompt(question, retrieved_chunks, history=history)
        return self.stream_text(
            prompt=prompt,
            model=self._settings.gemini_rag_model,
            system_instruction=self._build_rag_system_instruction(),
            max_output_tokens=self._settings.gemini_rag_max_output_tokens,
        )

    def generate_rag_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        *,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate an answer grounded strictly in retrieved knowledge chunks."""
        prompt = self.build_rag_prompt(question, retrieved_chunks, history=history)
        return self.generate_fast_text(
            prompt=prompt,
            model=self._settings.gemini_rag_model,
            system_instruction=self._build_rag_system_instruction(),
            max_output_tokens=self._settings.gemini_rag_max_output_tokens,
        )

    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        """Generate vector embeddings for one or more strings via Gemini embeddings."""
        if not texts:
            return []
        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self._settings.gemini_embedding_model,
                contents=texts,
                config=genai_types.EmbedContentConfig(task_type=task_type),
            )
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc

        embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = []
        for emb in embeddings:
            values = list(getattr(emb, "values", []) or [])
            if not values:
                raise GeminiServiceError(
                    "Gemini embedding API returned an empty embedding vector.",
                    status_code=502,
                )
            vectors.append(values)

        if len(vectors) != len(texts):
            raise GeminiServiceError(
                f"Expected {len(texts)} embeddings from Gemini, received {len(vectors)}.",
                status_code=502,
            )
        return vectors

    def test_connection(self) -> dict[str, Any]:
        """Verify live Gemini API connectivity with the configured fast model."""
        start = time.perf_counter()
        test_model = self._settings.gemini_fast_model
        try:
            reply = self.generate_fast_text(
                prompt="Reply with exactly: Gemini API connection successful.",
                model=test_model,
                system_instruction="Follow the user instruction verbatim.",
                max_output_tokens=128,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)
            return {
                "connected": True,
                "model": test_model,
                "rag_model": self._settings.gemini_rag_model,
                "deep_model": self._settings.gemini_model,
                "embedding_model": self._settings.gemini_embedding_model,
                "response": reply,
                "latency_ms": latency_ms,
                "message": "Gemini API connection successful.",
            }
        except GeminiServiceError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return {
                "connected": False,
                "model": test_model,
                "rag_model": self._settings.gemini_rag_model,
                "deep_model": self._settings.gemini_model,
                "embedding_model": self._settings.gemini_embedding_model,
                "response": None,
                "latency_ms": latency_ms,
                "message": exc.message,
                "status_code": exc.status_code,
            }
