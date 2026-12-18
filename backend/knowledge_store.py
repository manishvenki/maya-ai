"""Persistent JSON storage for text knowledge entries, chunks, and embeddings."""

from __future__ import annotations

import json
import math
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _unit_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return []
    return [v / norm for v in vector]


def _derive_title(content: str, explicit_title: str | None = None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:120]
    first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
    if not first_line:
        return "Untitled Knowledge Entry"
    return first_line[:80] + ("..." if len(first_line) > 80 else "")


class KnowledgeStore:
    """Thread-safe local persistence layer for knowledge entries and chunk vectors."""

    def __init__(self, file_path: Path) -> None:
        self._file_path = file_path
        self._lock = threading.RLock()
        self._entries: list[dict[str, Any]] = []
        self._normalized_index: list[dict[str, Any]] = []
        self._load()

    def _rebuild_index(self) -> None:
        """Precompute unit-normalized chunk vectors in memory for sub-millisecond search."""
        index: list[dict[str, Any]] = []
        for entry in self._entries:
            source = entry.get("source", "manual")
            for chunk in entry.get("chunks", []):
                embedding = chunk.get("embedding") or []
                unit_vec = _unit_normalize(embedding)
                if not unit_vec:
                    continue
                index.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "entry_id": chunk["entry_id"],
                        "entry_title": chunk.get("entry_title", entry.get("title", "")),
                        "file_name": entry.get("file_name") or entry.get("title", ""),
                        "file_type": entry.get("file_type", "text"),
                        "source": source,
                        "chunk_index": chunk["chunk_index"],
                        "page_number": chunk.get("page_number"),
                        "section": chunk.get("section"),
                        "text": chunk["text"],
                        "unit_vector": unit_vec,
                    }
                )
        self._normalized_index = index

    def _load(self) -> None:
        with self._lock:
            if not self._file_path.exists():
                self._entries = []
                self._normalized_index = []
                return
            try:
                raw = json.loads(self._file_path.read_text(encoding="utf-8"))
                entries = raw.get("entries", []) if isinstance(raw, dict) else []
                self._entries = entries if isinstance(entries, list) else []
            except (OSError, json.JSONDecodeError):
                self._entries = []
            self._rebuild_index()

    def _save(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": self._entries}
        tmp_path = self._file_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self._file_path)
        self._rebuild_index()

    def add_entry(
        self,
        *,
        content: str,
        chunks: list[dict[str, Any]],
        title: str | None = None,
        source: str = "manual",
        content_hash: str | None = None,
        file_name: str | None = None,
        file_type: str = "text",
        file_size: int | None = None,
        page_count: int | None = None,
        stored_path: str | None = None,
        status: str = "ready",
    ) -> dict[str, Any]:
        with self._lock:
            entry_id = uuid.uuid4().hex[:12]
            return self.upsert_entry(
                entry_id=entry_id,
                content=content,
                chunks=chunks,
                title=title,
                source=source,
                content_hash=content_hash,
                file_name=file_name,
                file_type=file_type,
                file_size=file_size,
                page_count=page_count,
                stored_path=stored_path,
                status=status,
            )

    def upsert_entry(
        self,
        *,
        entry_id: str,
        content: str,
        chunks: list[dict[str, Any]],
        title: str | None = None,
        source: str = "manual",
        content_hash: str | None = None,
        file_name: str | None = None,
        file_type: str = "text",
        file_size: int | None = None,
        page_count: int | None = None,
        stored_path: str | None = None,
        status: str = "ready",
    ) -> dict[str, Any]:
        with self._lock:
            created_at = datetime.now(timezone.utc).isoformat()
            resolved_title = _derive_title(content, title or file_name)
            resolved_file_name = file_name or resolved_title
            resolved_size = (
                file_size if file_size is not None else len(content.encode("utf-8"))
            )

            stored_chunks: list[dict[str, Any]] = []
            for idx, chunk in enumerate(chunks):
                stored_chunks.append(
                    {
                        "chunk_id": f"{entry_id}-c{idx + 1}",
                        "entry_id": entry_id,
                        "entry_title": resolved_title,
                        "chunk_index": idx,
                        "page_number": chunk.get("page_number"),
                        "section": chunk.get("section"),
                        "text": chunk["text"],
                        "embedding": chunk["embedding"],
                    }
                )

            existing_index = next(
                (i for i, item in enumerate(self._entries) if item["id"] == entry_id),
                None,
            )
            previous_summary = None
            previous_summary_at = None
            if existing_index is not None:
                prev = self._entries[existing_index]
                if prev.get("content_hash") == content_hash:
                    previous_summary = prev.get("summary")
                    previous_summary_at = prev.get("summary_generated_at")

            entry = {
                "id": entry_id,
                "title": resolved_title,
                "file_name": resolved_file_name,
                "file_type": file_type,
                "file_size": resolved_size,
                "page_count": page_count,
                "stored_path": stored_path,
                "status": status,
                "content": content,
                "source": source,
                "content_hash": content_hash,
                "created_at": created_at,
                "summary": previous_summary,
                "summary_generated_at": previous_summary_at,
                "chunks": stored_chunks,
            }
            if existing_index is not None:
                self._entries[existing_index] = entry
            else:
                self._entries.append(entry)
            self._save()
            return self._serialize_entry(entry)

    def find_by_content_hash(self, content_hash: str) -> dict[str, Any] | None:
        if not content_hash:
            return None
        with self._lock:
            for entry in self._entries:
                if entry.get("content_hash") == content_hash:
                    return self._serialize_document(entry)
            return None

    def get_full_document(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            for entry in self._entries:
                if entry["id"] == entry_id:
                    return {
                        "id": entry["id"],
                        "title": entry["title"],
                        "file_name": entry.get("file_name") or entry["title"],
                        "file_type": entry.get("file_type", "text"),
                        "file_size": entry.get("file_size")
                        or len((entry.get("content") or "").encode("utf-8")),
                        "page_count": entry.get("page_count"),
                        "content": entry.get("content", ""),
                        "summary": entry.get("summary"),
                        "summary_generated_at": entry.get("summary_generated_at"),
                        "created_at": entry.get("created_at"),
                    }
            return None

    def save_summary(self, entry_id: str, summary: str) -> dict[str, Any]:
        with self._lock:
            for entry in self._entries:
                if entry["id"] == entry_id:
                    entry["summary"] = summary
                    entry["summary_generated_at"] = datetime.now(
                        timezone.utc
                    ).isoformat()
                    self._save()
                    return self._serialize_document(entry)
            raise KeyError(f"Document '{entry_id}' was not found.")

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._serialize_document(entry) for entry in reversed(self._entries)]

    def get_entry_meta(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            for entry in self._entries:
                if entry["id"] == entry_id:
                    return {
                        "id": entry["id"],
                        "title": entry["title"],
                        "source": entry.get("source", "manual"),
                        "content_hash": entry.get("content_hash"),
                        "chunk_count": len(entry.get("chunks", [])),
                    }
            return None

    def list_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._serialize_entry(entry) for entry in reversed(self._entries)]

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            for entry in self._entries:
                if entry["id"] == entry_id:
                    return self._serialize_entry(entry)
            return None

    def delete_entry(self, entry_id: str) -> bool:
        with self._lock:
            target = next((e for e in self._entries if e["id"] == entry_id), None)
            if target is None:
                return False
            stored_path = target.get("stored_path")
            self._entries = [e for e in self._entries if e["id"] != entry_id]
            self._save()
            if stored_path:
                try:
                    p = Path(stored_path)
                    if p.exists() and p.is_file():
                        p.unlink()
                except OSError:
                    pass
            return True

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            all_chunks: list[dict[str, Any]] = []
            for entry in self._entries:
                all_chunks.extend(entry.get("chunks", []))
            return all_chunks

    def get_normalized_index(self) -> list[dict[str, Any]]:
        """Return pre-normalized chunk vectors for fast dot-product similarity search."""
        with self._lock:
            return list(self._normalized_index)

    def list_custom_titles(self) -> list[str]:
        """Return titles and filenames of uploaded/manual documents for lightweight intent routing."""
        with self._lock:
            titles: list[str] = []
            for entry in self._entries:
                if entry.get("source", "manual") == "docs/PERSONAL_KNOWLEDGE.md":
                    continue
                if entry.get("title"):
                    titles.append(entry["title"])
                fname = entry.get("file_name")
                if fname:
                    stem = Path(fname).stem
                    if stem and stem not in titles:
                        titles.append(stem)
            return titles

    def stats(self) -> dict[str, int]:
        with self._lock:
            total_entries = len(self._entries)
            total_chunks = sum(len(entry.get("chunks", [])) for entry in self._entries)
            return {
                "total_entries": total_entries,
                "total_chunks": total_chunks,
            }

    @staticmethod
    def _serialize_document(entry: dict[str, Any]) -> dict[str, Any]:
        chunks = entry.get("chunks", [])
        file_name = entry.get("file_name") or entry["title"]
        file_type = entry.get("file_type")
        if not file_type:
            suffix = Path(file_name).suffix.lower().lstrip(".")
            file_type = suffix if suffix else ("md" if entry.get("source", "").endswith(".md") else "txt")
        file_size = entry.get("file_size")
        if file_size is None:
            file_size = len((entry.get("content") or "").encode("utf-8"))
        summary = entry.get("summary")
        return {
            "id": entry["id"],
            "title": entry["title"],
            "file_name": file_name,
            "file_type": file_type,
            "file_size": file_size,
            "page_count": entry.get("page_count"),
            "status": entry.get("status", "ready"),
            "source": entry.get("source", "manual"),
            "uploaded_at": entry["created_at"],
            "chunk_count": len(chunks),
            "has_summary": bool(summary),
            "summary": summary,
            "summary_generated_at": entry.get("summary_generated_at"),
        }

    @staticmethod
    def _serialize_entry(entry: dict[str, Any]) -> dict[str, Any]:
        chunks = entry.get("chunks", [])
        return {
            "id": entry["id"],
            "title": entry["title"],
            "file_name": entry.get("file_name") or entry["title"],
            "file_type": entry.get("file_type", "text"),
            "file_size": entry.get("file_size")
            or len((entry.get("content") or "").encode("utf-8")),
            "status": entry.get("status", "ready"),
            "has_summary": bool(entry.get("summary")),
            "content": entry["content"],
            "source": entry.get("source", "manual"),
            "created_at": entry["created_at"],
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "chunk_index": c["chunk_index"],
                    "page_number": c.get("page_number"),
                    "section": c.get("section"),
                    "text": c["text"],
                }
                for c in chunks
            ],
        }
