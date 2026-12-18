"""Modular AI provider interface allowing future provider integrations alongside Gemini."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any


class AIProvider(ABC):
    """Common interface implemented by Maya's AI backend providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-friendly provider identifier (e.g., 'Google Gemini')."""

    @abstractmethod
    def generate_fast_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate a complete text response."""

    @abstractmethod
    def stream_text(
        self,
        prompt: str,
        *,
        model: str,
        system_instruction: str,
        max_output_tokens: int,
    ) -> Iterator[str]:
        """Stream text response deltas as they arrive."""

    @abstractmethod
    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        """Generate dense vector embeddings for semantic retrieval."""

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        """Verify live connectivity to the configured AI provider."""
