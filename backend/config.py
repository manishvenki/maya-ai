"""Application configuration loaded securely from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load .env from project root without overriding explicit process environment variables.
load_dotenv(dotenv_path=ENV_PATH)


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_path_env(name: str, default_relative: str) -> Path:
    raw = os.getenv(name, "").strip()
    candidate = Path(raw) if raw else Path(default_relative)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return candidate.resolve()


def _get_list_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the MAYA AI backend."""

    ai_provider: str
    gemini_api_key: str
    gemini_model: str
    gemini_fast_model: str
    gemini_rag_model: str
    gemini_embedding_model: str
    gemini_thinking_level: str
    gemini_max_output_tokens: int
    gemini_chat_max_output_tokens: int
    gemini_rag_max_output_tokens: int
    gemini_request_timeout_seconds: float
    gemini_fast_timeout_seconds: float
    enable_local_greeting_fastpath: bool
    chunk_size: int
    chunk_overlap: int
    rag_top_k: int
    rag_min_similarity: float
    host: str
    port: int
    cors_origins: tuple[str, ...]
    base_dir: Path
    data_file: Path
    uploads_dir: Path
    frontend_dir: Path
    max_upload_size_mb: int
    enable_personal_knowledge: bool
    personal_knowledge_file: Path
    is_serverless: bool

    @property
    def api_key_configured(self) -> bool:
        key = self.gemini_api_key.strip()
        if not key:
            return False
        placeholder_markers = ("your_", "replace_", "example", "insert_")
        return not any(marker in key.lower() for marker in placeholder_markers)


def load_settings() -> Settings:
    """Read configuration from environment variables and `.env`."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    is_serverless = bool(os.getenv("VERCEL"))
    custom_data_dir = os.getenv("DATA_DIR", "").strip()
    if custom_data_dir:
        storage_root = Path(custom_data_dir).resolve()
        data_file = storage_root / "knowledge_base.json"
        uploads_dir = storage_root / "uploads"
    elif is_serverless:
        storage_root = Path("/tmp/maya-ai")
        data_file = storage_root / "knowledge_base.json"
        uploads_dir = storage_root / "uploads"
    else:
        data_file = BASE_DIR / "data" / "knowledge_base.json"
        uploads_dir = BASE_DIR / "uploads"

    cors_list = _get_list_env(
        "CORS_ORIGINS",
        ["http://127.0.0.1:8000", "http://localhost:8000"],
    )

    return Settings(
        ai_provider=os.getenv("AI_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "models/gemini-4-hydrogen").strip(),
        gemini_fast_model=os.getenv(
            "GEMINI_FAST_MODEL", "models/gemini-3.1-flash-lite"
        ).strip(),
        gemini_rag_model=os.getenv(
            "GEMINI_RAG_MODEL", "models/gemini-3.1-flash-lite"
        ).strip(),
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip(),
        gemini_thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low").strip(),
        gemini_max_output_tokens=_get_int_env("GEMINI_MAX_OUTPUT_TOKENS", 65536),
        gemini_chat_max_output_tokens=_get_int_env(
            "GEMINI_CHAT_MAX_OUTPUT_TOKENS", 2048
        ),
        gemini_rag_max_output_tokens=_get_int_env(
            "GEMINI_RAG_MAX_OUTPUT_TOKENS", 2048
        ),
        gemini_request_timeout_seconds=_get_float_env(
            "GEMINI_REQUEST_TIMEOUT_SECONDS", 300.0
        ),
        gemini_fast_timeout_seconds=_get_float_env(
            "GEMINI_FAST_TIMEOUT_SECONDS", 45.0
        ),
        enable_local_greeting_fastpath=_get_bool_env(
            "ENABLE_LOCAL_GREETING_FASTPATH", False
        ),
        chunk_size=_get_int_env("RAG_CHUNK_SIZE", 500),
        chunk_overlap=_get_int_env("RAG_CHUNK_OVERLAP", 80),
        rag_top_k=_get_int_env("RAG_TOP_K", 4),
        rag_min_similarity=_get_float_env("RAG_MIN_SIMILARITY", 0.60),
        host=os.getenv("HOST", "127.0.0.1").strip(),
        port=_get_int_env("PORT", 8000),
        cors_origins=tuple(cors_list),
        base_dir=BASE_DIR,
        data_file=data_file,
        uploads_dir=uploads_dir,
        frontend_dir=BASE_DIR / "frontend",
        max_upload_size_mb=_get_int_env("MAX_UPLOAD_SIZE_MB", 15),
        enable_personal_knowledge=_get_bool_env("ENABLE_PERSONAL_KNOWLEDGE", True),
        personal_knowledge_file=_resolve_path_env(
            "PERSONAL_KNOWLEDGE_PATH", "docs/PERSONAL_KNOWLEDGE.md"
        ),
        is_serverless=is_serverless,
    )


settings = load_settings()
