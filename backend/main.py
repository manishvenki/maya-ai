"""FastAPI application entry point for MAYA – Personal AI Knowledge Assistant."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.chat_router import ChatRouter
from backend.config import settings
from backend.document_extractor import DocumentExtractionError, SUPPORTED_EXTENSIONS
from backend.document_rag_service import DocumentRAGService
from backend.gemini_service import GeminiService, GeminiServiceError
from backend.knowledge_store import KnowledgeStore
from backend.normal_chat_service import NormalChatService
from backend.rag_service import RAGService
from backend.summary_service import SummaryService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

knowledge_store = KnowledgeStore(settings.data_file)
gemini_service = GeminiService(settings)
rag_service = RAGService(settings, gemini_service, knowledge_store)
summary_service = SummaryService(settings, gemini_service, knowledge_store)
chat_router = ChatRouter(settings, knowledge_store)
normal_chat_service = NormalChatService(settings, gemini_service, knowledge_store)
document_rag_service = DocumentRAGService(
    settings, gemini_service, rag_service, knowledge_store
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Sync docs/PERSONAL_KNOWLEDGE.md into the existing vector store on startup."""
    if settings.api_key_configured or not settings.enable_personal_knowledge:
        try:
            sync_result = rag_service.sync_personal_knowledge()
            logger.info("Personal knowledge sync on startup: %s", sync_result)
        except GeminiServiceError as exc:
            logger.warning("Personal knowledge sync skipped on startup: %s", exc.message)
        except Exception as exc:
            logger.warning("Personal knowledge sync error on startup: %s", exc)
    yield


app = FastAPI(
    title="MAYA – Personal AI Knowledge Assistant",
    description="Upload PDF, DOCX, or TXT documents, generate structured summaries, and ask grounded questions with Google Gemini.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


app.mount("/static", StaticFiles(directory=settings.frontend_dir), name="static")


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=6000)
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional list of document IDs to focus Document Q&A on.",
    )
    history: Optional[list[HistoryTurn]] = Field(
        default=None,
        description="Optional recent conversation turns for natural follow-up context.",
    )
    mode: Optional[Literal["auto", "normal_chat", "document_rag"]] = Field(
        default="auto",
        description="Routing mode: 'auto' (default), 'normal_chat', or 'document_rag'.",
    )


class SummarizeRequest(BaseModel):
    regenerate: bool = Field(
        default=False,
        description="Force regeneration even when a cached summary exists.",
    )


def _format_sse(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(settings.frontend_dir / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict:
    docs = knowledge_store.list_documents()
    return {
        "status": "ok",
        "app": "MAYA",
        "provider": gemini_service.provider_name,
        "ready": settings.api_key_configured,
        "document_count": len(docs),
    }


@app.get("/api/settings")
def get_settings() -> dict:
    """Expose safe, non-sensitive Maya settings for the Settings panel (never exposes secrets)."""
    return {
        "app_name": "MAYA",
        "tagline": "Your Personal AI Knowledge Assistant",
        "provider": gemini_service.provider_name,
        "provider_key": settings.ai_provider,
        "provider_ready": settings.api_key_configured,
        "supported_file_types": sorted(ext.lstrip(".").upper() for ext in SUPPORTED_EXTENSIONS),
        "max_upload_size_mb": settings.max_upload_size_mb,
        "personal_knowledge": rag_service.personal_knowledge_status(),
    }


@app.get("/api/documents")
def list_documents() -> dict:
    docs = knowledge_store.list_documents()
    return {
        "documents": docs,
        "total_documents": len(docs),
    }


@app.post("/api/documents/upload", status_code=201)
async def upload_documents(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Please choose at least one file to upload.")

    uploaded: list[dict] = []
    errors: list[dict] = []

    for upload in files:
        filename = upload.filename or "document"
        try:
            content = await upload.read()
            result = rag_service.ingest_uploaded_document(filename, content)
            uploaded.append(result)
        except DocumentExtractionError as exc:
            errors.append(
                {
                    "file_name": filename,
                    "error": exc.message,
                    "status_code": exc.status_code,
                }
            )
        except GeminiServiceError as exc:
            errors.append(
                {
                    "file_name": filename,
                    "error": exc.message,
                    "status_code": exc.status_code,
                }
            )
        except Exception as exc:
            logger.exception("Failed processing uploaded file %s", filename)
            errors.append(
                {
                    "file_name": filename,
                    "error": f"Unable to process '{filename}': {exc}",
                    "status_code": 500,
                }
            )

    if not uploaded and errors:
        first = errors[0]
        raise HTTPException(
            status_code=first.get("status_code", 400),
            detail=first["error"],
        )

    docs = knowledge_store.list_documents()
    return {
        "uploaded": uploaded,
        "errors": errors,
        "documents": docs,
        "total_documents": len(docs),
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    deleted = knowledge_store.delete_entry(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    docs = knowledge_store.list_documents()
    return {
        "deleted": True,
        "id": doc_id,
        "total_documents": len(docs),
    }


@app.post("/api/documents/{doc_id}/summarize")
def summarize_document(
    doc_id: str,
    payload: Optional[SummarizeRequest] = None,
) -> dict:
    regenerate = bool(payload.regenerate) if payload else False
    try:
        return summary_service.summarize_document(doc_id, regenerate=regenerate)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/documents/sync-profile")
def sync_personal_profile() -> dict:
    try:
        return rag_service.sync_personal_knowledge(force=True)
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict:
    request_start = time.perf_counter()
    selected_ids = [d for d in (payload.document_ids or []) if d]
    history = [turn.model_dump() for turn in (payload.history or [])]
    forced = None if payload.mode in (None, "auto") else payload.mode
    decision = chat_router.route(
        payload.question,
        forced_mode=forced,
        selected_document_ids=selected_ids or None,
    )

    try:
        if decision.route == "document_rag":
            return document_rag_service.answer(
                payload.question,
                decision=decision,
                request_start=request_start,
                document_ids=selected_ids or None,
                history=history or None,
            )
        return normal_chat_service.answer(
            payload.question,
            decision=decision,
            request_start=request_start,
            history=history or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    request_start = time.perf_counter()
    selected_ids = [d for d in (payload.document_ids or []) if d]
    history = [turn.model_dump() for turn in (payload.history or [])]
    forced = None if payload.mode in (None, "auto") else payload.mode
    decision = chat_router.route(
        payload.question,
        forced_mode=forced,
        selected_document_ids=selected_ids or None,
    )

    def event_generator():
        try:
            stream = (
                document_rag_service.stream_events(
                    payload.question,
                    decision=decision,
                    request_start=request_start,
                    document_ids=selected_ids or None,
                    history=history or None,
                )
                if decision.route == "document_rag"
                else normal_chat_service.stream_events(
                    payload.question,
                    decision=decision,
                    request_start=request_start,
                    history=history or None,
                )
            )
            for event_name, event_payload in stream:
                yield _format_sse(event_name, event_payload)
        except ValueError as exc:
            yield _format_sse("error", {"detail": str(exc), "status_code": 400})
        except GeminiServiceError as exc:
            yield _format_sse(
                "error", {"detail": exc.message, "status_code": exc.status_code}
            )
        except Exception as exc:
            logger.exception("Unhandled error during /api/chat/stream")
            yield _format_sse(
                "error",
                {"detail": f"Something went wrong while generating a reply: {exc}", "status_code": 500},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
