"""Text chunking, Gemini embedding indexing, cosine similarity retrieval, and RAG orchestration."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from typing import Any

from backend.config import Settings
from backend.document_extractor import extract_document
from backend.gemini_service import GeminiService
from backend.knowledge_store import KnowledgeStore, _unit_normalize

PERSONAL_KNOWLEDGE_ENTRY_ID = "personal-knowledge"
PERSONAL_KNOWLEDGE_TITLE = "Personal Knowledge Profile (docs/PERSONAL_KNOWLEDGE.md)"
RETRIEVAL_METHOD = "local_embeddings_cosine_similarity"

_QUERY_STOPWORDS = {
    "what", "does", "do", "did", "is", "are", "was", "were", "the", "a", "an",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "about", "my",
    "your", "his", "her", "their", "our", "this", "that", "these", "those",
    "say", "says", "said", "tell", "me", "find", "show", "give", "list",
    "summarize", "summarise", "compare", "extract", "search", "document",
    "documents", "doc", "docs", "file", "files", "pdf", "pdfs", "notes",
    "knowledge", "base", "uploaded", "saved", "provided", "used", "using",
    "how", "who", "when", "where", "why", "which", "and", "or", "not", "can",
}


def _extract_focus_terms(query: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9.+#_-]{2,}", query.lower())
    return {tok for tok in tokens if tok not in _QUERY_STOPWORDS}
RETRIEVAL_METHOD_NOTE = (
    "Local text chunking with Gemini embeddings (gemini-embedding-001) and cosine "
    "similarity retrieval. Gemini File Search timed out with models/gemini-4-hydrogen "
    "via interactions.create, so explicit local vector retrieval is used."
)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    overlap = max(0, min(chunk_overlap, chunk_size // 2))
    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = normalized[start:end]
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", "! ", "? ", "; ", " "):
                candidate = window.rfind(sep)
                if candidate >= int(chunk_size * 0.4):
                    split_pos = candidate + len(sep)
                    break
            if split_pos > 0:
                end = start + split_pos

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def chunk_markdown_document(
    text: str, chunk_size: int = 800, chunk_overlap: int = 80
) -> list[str]:
    """Chunk Markdown by `## ` sections first so each profile topic retrieves cleanly."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    raw_sections = re.split(r"(?m)^(?=##\s+)", normalized)
    chunks: list[str] = []
    for section in raw_sections:
        piece = section.strip()
        if not piece:
            continue
        if len(piece) <= chunk_size:
            chunks.append(piece)
        else:
            chunks.extend(chunk_text(piece, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class RAGService:
    """Coordinates knowledge ingestion, semantic chunk retrieval, and grounded generation."""

    def __init__(
        self,
        settings: Settings,
        gemini_service: GeminiService,
        knowledge_store: KnowledgeStore,
    ) -> None:
        self._settings = settings
        self._gemini = gemini_service
        self._store = knowledge_store
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cache_lock = threading.RLock()
        self._query_cache_max = 128

    def _embed_query_cached(self, question: str) -> tuple[list[float], float, bool]:
        """Return `(unit_query_vector, elapsed_ms, cache_hit)` using an in-memory LRU cache."""
        cache_key = " ".join(question.strip().lower().split())
        start = time.perf_counter()

        with self._query_cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
                return cached, elapsed_ms, True

        raw_vector = self._gemini.embed_texts(
            [question], task_type="RETRIEVAL_QUERY"
        )[0]
        unit_vector = _unit_normalize(raw_vector)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        with self._query_cache_lock:
            self._query_cache[cache_key] = unit_vector
            self._query_cache.move_to_end(cache_key)
            if len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)

        return unit_vector, elapsed_ms, False

    def personal_knowledge_status(self) -> dict[str, Any]:
        """Return safe, non-sensitive status metadata for the synced personal profile."""
        meta = self._store.get_entry_meta(PERSONAL_KNOWLEDGE_ENTRY_ID)
        try:
            display_path = str(
                self._settings.personal_knowledge_file.relative_to(
                    self._settings.base_dir
                )
            ).replace("\\", "/")
        except ValueError:
            display_path = self._settings.personal_knowledge_file.name

        return {
            "enabled": self._settings.enable_personal_knowledge,
            "file_exists": self._settings.personal_knowledge_file.exists(),
            "loaded": meta is not None,
            "path": display_path,
            "chunk_count": meta["chunk_count"] if meta else 0,
        }

    def sync_personal_knowledge(self, *, force: bool = False) -> dict[str, Any]:
        """Sync `docs/PERSONAL_KNOWLEDGE.md` into the existing KnowledgeStore if changed."""
        if not self._settings.enable_personal_knowledge:
            removed = self._store.delete_entry(PERSONAL_KNOWLEDGE_ENTRY_ID)
            stats = self._store.stats()
            return {
                "enabled": False,
                "synced": False,
                "updated": False,
                "removed": removed,
                "reason": "disabled_by_config",
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
            }

        profile_path = self._settings.personal_knowledge_file
        if not profile_path.exists():
            stats = self._store.stats()
            return {
                "enabled": True,
                "synced": False,
                "updated": False,
                "reason": "file_not_found",
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
            }

        content = profile_path.read_text(encoding="utf-8").strip()
        if not content:
            stats = self._store.stats()
            return {
                "enabled": True,
                "synced": False,
                "updated": False,
                "reason": "file_empty",
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
            }

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        existing = self._store.get_entry_meta(PERSONAL_KNOWLEDGE_ENTRY_ID)
        if existing and existing.get("content_hash") == content_hash and not force:
            stats = self._store.stats()
            return {
                "enabled": True,
                "synced": True,
                "updated": False,
                "entry_id": PERSONAL_KNOWLEDGE_ENTRY_ID,
                "chunk_count": existing["chunk_count"],
                "total_entries": stats["total_entries"],
                "total_chunks": stats["total_chunks"],
            }

        text_chunks = chunk_markdown_document(
            content,
            chunk_size=max(self._settings.chunk_size, 1200),
            chunk_overlap=self._settings.chunk_overlap,
        )
        vectors = self._gemini.embed_texts(
            text_chunks, task_type="RETRIEVAL_DOCUMENT"
        )
        chunk_records = [
            {"text": chunk_text_item, "embedding": vector}
            for chunk_text_item, vector in zip(text_chunks, vectors)
        ]

        try:
            source_label = str(
                profile_path.relative_to(self._settings.base_dir)
            ).replace("\\", "/")
        except ValueError:
            source_label = profile_path.name

        entry = self._store.upsert_entry(
            entry_id=PERSONAL_KNOWLEDGE_ENTRY_ID,
            content=content,
            chunks=chunk_records,
            title=PERSONAL_KNOWLEDGE_TITLE,
            file_name="PERSONAL_KNOWLEDGE.md",
            file_type="md",
            file_size=len(content.encode("utf-8")),
            source=source_label,
            content_hash=content_hash,
        )
        stats = self._store.stats()
        return {
            "enabled": True,
            "synced": True,
            "updated": True,
            "entry_id": entry["id"],
            "chunk_count": entry["chunk_count"],
            "total_entries": stats["total_entries"],
            "total_chunks": stats["total_chunks"],
        }

    def _embed_batches(
        self, texts: list[str], *, batch_size: int = 40
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(
                self._gemini.embed_texts(batch, task_type="RETRIEVAL_DOCUMENT")
            )
        return vectors

    def ingest_uploaded_document(
        self, raw_filename: str | None, file_bytes: bytes
    ) -> dict[str, Any]:
        """Validate, extract, deduplicate, chunk, embed, and store an uploaded document."""
        extracted = extract_document(
            raw_filename,
            file_bytes,
            max_size_mb=self._settings.max_upload_size_mb,
        )

        # Prevent duplicate processing when the exact same document is already indexed.
        existing = self._store.find_by_content_hash(extracted.content_hash)
        if existing is not None:
            return {
                "document": existing,
                "duplicate": True,
                "message": f"'{extracted.file_name}' is already in your library.",
            }

        chunk_items: list[dict[str, Any]] = []
        for section in extracted.sections:
            sec_chunks = chunk_text(
                section["text"],
                chunk_size=max(self._settings.chunk_size, 700),
                chunk_overlap=self._settings.chunk_overlap,
            )
            for piece in sec_chunks:
                chunk_items.append(
                    {
                        "text": piece,
                        "page_number": section.get("page_number"),
                        "section": section.get("section"),
                    }
                )

        if not chunk_items:
            raise ValueError("Extracted document did not produce any indexable text.")

        vectors = self._embed_batches([item["text"] for item in chunk_items])
        chunk_records = [
            {
                "text": item["text"],
                "page_number": item["page_number"],
                "section": item["section"],
                "embedding": vec,
            }
            for item, vec in zip(chunk_items, vectors)
        ]

        # Save sanitized copy in uploads/ for auditability; removed automatically on delete.
        self._settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        stored_file = (
            self._settings.uploads_dir
            / f"{extracted.content_hash[:10]}_{extracted.file_name}"
        )
        stored_file.write_bytes(file_bytes)

        created = self._store.add_entry(
            content=extracted.full_text,
            chunks=chunk_records,
            title=extracted.file_name,
            file_name=extracted.file_name,
            file_type=extracted.file_type,
            file_size=extracted.file_size,
            page_count=extracted.page_count,
            stored_path=str(stored_file),
            source="upload",
            content_hash=extracted.content_hash,
            status="ready",
        )
        doc_view = next(
            (d for d in self._store.list_documents() if d["id"] == created["id"]),
            created,
        )
        return {
            "document": doc_view,
            "duplicate": False,
            "message": f"Uploaded and indexed '{extracted.file_name}' ({created['chunk_count']} sections).",
        }

    def retrieve_with_metrics(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Embed the query (cached) and search pre-normalized in-memory vectors with optional doc scoping."""
        normalized_index = self._store.get_normalized_index()
        if document_ids:
            allowed_ids = set(document_ids)
            normalized_index = [
                item for item in normalized_index if item["entry_id"] in allowed_ids
            ]

        if not normalized_index:
            return {
                "chunks": [],
                "embedding_ms": 0.0,
                "embedding_cache_hit": False,
                "vector_retrieval_ms": 0.0,
            }

        query_unit, embedding_ms, cache_hit = self._embed_query_cached(question)
        if not query_unit:
            return {
                "chunks": [],
                "embedding_ms": embedding_ms,
                "embedding_cache_hit": cache_hit,
                "vector_retrieval_ms": 0.0,
            }

        retrieval_start = time.perf_counter()
        threshold = (
            self._settings.rag_min_similarity
            if min_similarity is None
            else min_similarity
        )
        limit = self._settings.rag_top_k if top_k is None else top_k
        if document_ids and len(document_ids) > 1:
            limit = max(limit, min(8, len(document_ids) * 3))

        scored_all: list[dict[str, Any]] = []
        scored: list[dict[str, Any]] = []
        q_len = len(query_unit)
        focus_terms = _extract_focus_terms(question)
        for item in normalized_index:
            chunk_unit = item["unit_vector"]
            if len(chunk_unit) != q_len:
                continue
            semantic_score = sum(a * b for a, b in zip(query_unit, chunk_unit))
            lexical_boost = 0.0
            if focus_terms:
                chunk_lower = item["text"].lower()
                hits = sum(1 for term in focus_terms if term in chunk_lower)
                if hits > 0:
                    lexical_boost = min(0.12, 0.12 * (hits / len(focus_terms)))
            score = min(1.0, semantic_score + lexical_boost)
            record = {
                "chunk_id": item["chunk_id"],
                "entry_id": item["entry_id"],
                "entry_title": item["entry_title"],
                "file_name": item.get("file_name") or item["entry_title"],
                "file_type": item.get("file_type", "text"),
                "source": item["source"],
                "chunk_index": item["chunk_index"],
                "page_number": item.get("page_number"),
                "section": item.get("section"),
                "score": round(score, 4),
                "text": item["text"],
            }
            scored_all.append(record)
            if score >= threshold:
                scored.append(record)

        scored.sort(key=lambda item: item["score"], reverse=True)

        # When comparing multiple selected documents, guarantee top coverage from each selected doc.
        selected_results: list[dict[str, Any]] = []
        if document_ids and len(document_ids) > 1 and scored:
            seen_ids: set[str] = set()
            for doc_id in document_ids:
                best_for_doc = next((c for c in scored if c["entry_id"] == doc_id), None)
                if best_for_doc is None:
                    doc_candidates = sorted(
                        (c for c in scored_all if c["entry_id"] == doc_id),
                        key=lambda x: x["score"],
                        reverse=True,
                    )
                    if doc_candidates and doc_candidates[0]["score"] >= 0.45:
                        best_for_doc = doc_candidates[0]
                if best_for_doc and best_for_doc["chunk_id"] not in seen_ids:
                    selected_results.append(best_for_doc)
                    seen_ids.add(best_for_doc["chunk_id"])
            for item in scored:
                if len(selected_results) >= limit:
                    break
                if item["chunk_id"] not in seen_ids:
                    selected_results.append(item)
                    seen_ids.add(item["chunk_id"])
        else:
            selected_results = scored[:limit]

        # For broad overview questions scoped to explicit selected doc(s) (e.g., "explain this document"),
        # fall back to the top chunks of those selected documents when no specific focus terms exist.
        if not selected_results and document_ids and not focus_terms:
            scored_all.sort(key=lambda item: item["score"], reverse=True)
            selected_results = scored_all[:limit]

        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 3)
        return {
            "chunks": selected_results,
            "embedding_ms": embedding_ms,
            "embedding_cache_hit": cache_hit,
            "vector_retrieval_ms": retrieval_ms,
        }

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """Embed the question and return top matching chunks ranked by cosine similarity."""
        return self.retrieve_with_metrics(
            question, top_k=top_k, min_similarity=min_similarity
        )["chunks"]
