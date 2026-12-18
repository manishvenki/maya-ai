# MAYA AI

**Your Personal AI Document Assistant.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-google--genai-FACC15?logo=google&logoColor=18181B)](https://ai.google.dev/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-18181B?logo=vercel&logoColor=white)](https://maya-ai-psi.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-FACC15.svg)](LICENSE)

---

## 1. Project Introduction

**MAYA AI** is a lightweight, personal AI document assistant built with **FastAPI**, **Vanilla HTML/CSS/JavaScript**, and the official **Google GenAI Python SDK (`google-genai`)**. Upload **PDF**, **DOCX**, or **TXT** documents, generate structured 6-section summaries on demand, and ask natural-language questions grounded directly in your files with source and page citations.

---

## 2. Project Overview

MAYA AI is designed to feel like a calm, responsive personal assistant rather than a developer debugging dashboard. Under the hood, it separates ordinary conversation from document-grounded Retrieval-Augmented Generation (RAG):

- **General conversation & greetings** stream directly from Google Gemini (`models/gemini-3.1-flash-lite`) with zero embedding or vector-search latency.
- **Document questions** run through a cached, pre-normalized in-memory vector search over Gemini embeddings (`gemini-embedding-001`) and return grounded answers citing exact document names and page/section references.
- **Document summarization** creates structured, cached summaries from the selected document alone, using hierarchical summarization for long files.

---

## 3. Features

- **Multi-Format Document Upload:** Drag-and-drop or browse multiple `.pdf`, `.docx`, and `.txt` files with size validation, filename sanitization, upload progress feedback, and SHA-256 deduplication.
- **Structured Document Summaries:** One-click 6-section summaries (*Overview, Main Topics, Important Points, Key Findings, Important Dates or Numbers, Conclusion*) with caching, regeneration, and hierarchical support for long documents.
- **Single & Multi-Document Q&A:** Ask questions across your entire library or check specific documents to focus answers and compare multiple files side by side.
- **Source & Page Citations:** Grounded answers display source chips (e.g., `Apollo_Solar_Q3_Report.pdf · Page 2`) and clearly state when requested information is absent from the uploaded documents.
- **Dual-Flow Smart Routing:** Deterministic `< 1 ms` intent router separates normal Gemini chat from document RAG without extra LLM classification calls.
- **Live Streaming Responses:** Server-Sent Events (`POST /api/chat/stream`) render Markdown, bullet lists, and formatted code blocks as tokens arrive.
- **Responsive Yellow-Themed UI:** Minimal, spacious interface (`#FACC15`, `#FEF9C3`, `#FFFDF5`) across desktop, laptop, tablet, and mobile screens.
- **Modular AI Provider Layer:** Clean `AIProvider` interface with Google Gemini configured as the default server-side provider.

---

## 4. Screenshots

### Main Interface
![MAYA AI Home Interface](docs/screenshots/maya-home.png)

### Live AI Chat & Code Formatting
![MAYA AI Normal Chat](docs/screenshots/maya-chat.png)

### Multi-Document Upload & Document Library
![MAYA AI Document Upload](docs/screenshots/maya-upload.png)

### Structured 6-Section Document Summary
![MAYA AI Document Summary](docs/screenshots/maya-summary.png)

### Grounded Document Q&A with Page Citations
![MAYA AI Document Q&A](docs/screenshots/maya-qa.png)

### Responsive Mobile Interface
![MAYA AI Mobile View](docs/screenshots/maya-mobile.png)

---

## 5. Application Workflow

1. **Upload:** The user drops or selects `.pdf`, `.docx`, or `.txt` files in Maya's sidebar.
2. **Extract & Index:** FastAPI validates type and size, extracts page/section-tagged text, deduplicates via SHA-256 hash, splits text into overlapping chunks, embeds chunks once via `gemini-embedding-001`, and persists them to the local store.
3. **Summarize (Optional):** Clicking **Summarize** generates and caches a structured 6-section summary from the selected document.
4. **Route & Answer:** When the user sends a message:
   - Greetings and general questions route directly to **Gemini Chat** (streaming with zero RAG work).
   - Document questions (or queries with selected documents) route to **Document Q&A**, retrieve relevant chunks, and stream a cited, grounded Gemini response.

---

## 6. Architecture Overview

```mermaid
flowchart LR
    U["User Browser (Maya Yellow UI)"] -->|HTTP / SSE| API["FastAPI Backend (backend/main.py)"]
    API -->|Upload PDF/DOCX/TXT| EXT["Document Extractor (pypdf / python-docx)"]
    EXT --> RAG["RAG Service (Chunking + Embedding + Cache)"]
    RAG --> STORE["Knowledge Store (JSON + Pre-Normalized Vector Index)"]
    API -->|Summarize| SUM["Summary Service (6-Section + Hierarchical)"]
    SUM --> STORE
    SUM --> GEM["Gemini Service (AIProvider / google-genai)"]
    API -->|Chat / Stream| ROUTER["Chat Router (<1ms Deterministic)"]
    ROUTER -->|Normal Chat| NORMAL["Normal Chat Service"]
    ROUTER -->|Document Q&A| DOCRAG["Document RAG Service"]
    DOCRAG --> RAG
    NORMAL --> GEM
    DOCRAG --> GEM
    GEM -->|API Key Server-Side| GAPI["Google Gemini API"]
```

---

## 7. Technology Stack

| Layer | Technology |
| --- | --- |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (zero frontend build tooling required) |
| **Backend** | Python 3.11+, FastAPI, Uvicorn |
| **AI Provider & SDK** | Google Gemini API via official `google-genai` Python SDK |
| **Embeddings & Retrieval** | `gemini-embedding-001` (3072-dim), pre-normalized cosine similarity + focus-term hybrid boost + LRU query cache |
| **Document Extraction** | `pypdf` (page-aware PDF extraction), `python-docx` (headings, paragraphs, tables), UTF-8/fallback TXT decoder |
| **Storage** | Persistent thread-safe JSON document & vector store (`data/knowledge_base.json`) |
| **Deployment Config** | `vercel.json` + `api/index.py` (Vercel), `run.py` / `run.bat` (local), configurable `CORS_ORIGINS` & `MAYA_API_BASE_URL` |

---

## 8. AI and RAG Implementation

- **Intent Routing (`backend/chat_router.py`):** Defaults to `normal_chat` for greetings, coding help, and general questions. Routes to `document_rag` only when documents are selected in the library or the prompt references uploaded files, documents, summaries, deadlines, chapters, or saved knowledge.
- **No Repeated Document Embeddings:** Uploaded documents are embedded once at ingestion time and deduplicated by SHA-256 hash.
- **Fast Vector Search:** Chunk vectors are unit-normalized once in memory (`KnowledgeStore._rebuild_index`), turning cosine similarity into a sub-millisecond dot product. Repeated queries hit a 128-entry in-memory LRU embedding cache.
- **Similarity Threshold & Grounding:** Chunks below `RAG_MIN_SIMILARITY` (`0.60` default) are filtered out. When no relevant excerpts match, Maya returns a clear not-found response without calling Gemini or fabricating facts.
- **Multi-Document Comparison:** When multiple documents are selected in the library, retrieval ensures coverage across each selected file before prompting Gemini.
- **Hierarchical Summarization:** Documents longer than 18,000 characters are summarized in overlapping 12,000-character parts and synthesized into the final 6-section summary.

---

## 9. Project Folder Structure

```text
maya-ai/
├── api/
│   └── index.py                  # Vercel Python ASGI entrypoint exporting FastAPI app
├── backend/
│   ├── __init__.py
│   ├── ai_provider.py            # Modular AIProvider abstract interface
│   ├── chat_router.py            # Deterministic Normal Chat vs Document Q&A router
│   ├── config.py                 # Environment variable loader and storage paths
│   ├── document_extractor.py     # PDF, DOCX, and TXT validation & extraction
│   ├── document_rag_service.py   # Document-grounded RAG orchestration & SSE streaming
│   ├── gemini_service.py         # Google Gemini SDK wrapper (streaming, embeddings, errors)
│   ├── knowledge_store.py        # Thread-safe JSON store & pre-normalized vector index
│   ├── main.py                   # FastAPI app, CORS, security headers, REST & SSE routes
│   ├── normal_chat_service.py    # Direct Gemini chat service (zero RAG overhead)
│   ├── rag_service.py            # Document ingestion, chunking, LRU query cache, retrieval
│   └── summary_service.py        # 6-section cached & hierarchical summarization
├── docs/
│   ├── PERSONAL_KNOWLEDGE.md     # Optional editable personal knowledge profile
│   └── screenshots/              # Genuine live screenshots of MAYA AI
│       ├── maya-home.png
│       ├── maya-chat.png
│       ├── maya-upload.png
│       ├── maya-summary.png
│       ├── maya-qa.png
│       └── maya-mobile.png
├── frontend/
│   ├── app.js                    # Upload progress, Markdown renderer, SSE client, modals
│   ├── config.js                 # Optional external API base URL configuration
│   ├── index.html                # Single-page MAYA AI interface
│   └── style.css                 # Minimal yellow-themed responsive design system
├── .env.example                  # Sample environment variables (no real keys)
├── .gitignore                    # Excludes .env, .venv, data/, uploads/, .vercel/
├── LICENSE                       # MIT License
├── README.md
├── requirements.txt              # Production Python dependencies
├── run.bat                       # Windows quick launcher
├── run.py                        # Cross-platform Python launcher
└── vercel.json                   # Vercel routing, function config, and security headers
```

---

## 10. Prerequisites

- **Python 3.11+** (tested on Python 3.12)
- **pip** (Python package installer)
- A **Google AI Studio Gemini API key** from [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

---

## 11. Local Installation

```bash
git clone https://github.com/manishvenki/maya-ai.git
cd maya-ai
```

Create and activate a virtual environment:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 12. Environment Configuration

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your real `GEMINI_API_KEY`. Never commit `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `AI_PROVIDER` | `gemini` | Active AI provider identifier |
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key (backend only) |
| `GEMINI_FAST_MODEL` | `models/gemini-3.1-flash-lite` | Fast streaming Gemini model for normal chat |
| `GEMINI_RAG_MODEL` | `models/gemini-3.1-flash-lite` | Gemini model for document Q&A and summaries |
| `GEMINI_MODEL` | `models/gemini-4-hydrogen` | Optional deep reasoning Gemini model (`interactions.create`) |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for document indexing and retrieval |
| `MAX_UPLOAD_SIZE_MB` | `15` | Maximum upload size per file (MB) |
| `RAG_MIN_SIMILARITY` | `0.60` | Minimum similarity score to include a chunk |
| `RAG_TOP_K` | `4` | Maximum chunks retrieved for single-doc/general Q&A |
| `CORS_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated allowed browser origins |
| `DATA_DIR` | *(local `data/`)* | Optional override for persistent storage directory |
| `ENABLE_PERSONAL_KNOWLEDGE` | `false` (in `.env.example`) | Set `true` locally to sync `docs/PERSONAL_KNOWLEDGE.md` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Local server bind host and port |

---

## 13. Frontend Setup

The frontend is pure HTML, CSS, and Vanilla JavaScript located in `frontend/`—no Node.js build step or bundler is required.

- When running locally via FastAPI (`run.py`), the frontend is served automatically at `/` and `/static/*` using same-origin API requests.
- If you host `frontend/` separately from the FastAPI backend, set `window.MAYA_API_BASE_URL` in `frontend/config.js` to your deployed HTTPS FastAPI origin (for example, `https://your-maya-api.onrender.com`) and include your frontend origin in the backend's `CORS_ORIGINS` environment variable.

---

## 14. Backend Setup

All backend dependencies are listed in `requirements.txt`:

- `fastapi` & `uvicorn[standard]` — ASGI web framework and server
- `google-genai` — Official Google Gemini Python SDK
- `python-dotenv` — `.env` loading
- `python-multipart` — Multipart file uploads
- `pypdf` — Page-by-page PDF text extraction
- `python-docx` — DOCX headings, paragraphs, and tables extraction

---

## 15. Running the Application

```powershell
# Recommended: Python launcher
.\.venv\Scripts\python.exe run.py

# With auto-reload during development
.\.venv\Scripts\python.exe run.py --reload

# Windows one-click batch launcher (creates .venv automatically on first run)
.\run.bat
```

Open **http://127.0.0.1:8000** in your browser.

---

## 16. API Overview

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves Maya's single-page frontend |
| `GET` | `/api/health` | Health status, active AI provider, readiness, and document count |
| `GET` | `/api/settings` | Non-sensitive Maya configuration (provider, file types, max size) |
| `GET` | `/api/documents` | Lists all uploaded/indexed documents with summary availability |
| `POST` | `/api/documents/upload` | Multipart upload for one or more `.pdf`, `.docx`, or `.txt` files |
| `POST` | `/api/documents/{id}/summarize` | Returns cached or newly generated 6-section summary (`{"regenerate": true}` optional) |
| `DELETE` | `/api/documents/{id}` | Deletes a document, its stored chunks/embeddings, and its uploaded file |
| `POST` | `/api/documents/sync-profile` | Re-syncs `docs/PERSONAL_KNOWLEDGE.md` when enabled |
| `POST` | `/api/chat` | Non-streaming Normal Chat or Document Q&A |
| `POST` | `/api/chat/stream` | Server-Sent Events (SSE) streaming Normal Chat or Document Q&A |

---

## 17. Document Processing Workflow

1. **Validation:** Checks extension (`.pdf`, `.docx`, `.txt`), non-empty body, and `MAX_UPLOAD_SIZE_MB` limit; sanitizes filenames to prevent path traversal.
2. **Extraction:**
   - **PDF:** Extracts text per page (`Page 1`, `Page 2`, ...) and rejects password-locked or image-only PDFs with clear error messages.
   - **DOCX:** Extracts paragraphs grouped under heading styles plus table rows.
   - **TXT:** Decodes UTF-8 / UTF-8-SIG / CP1252 / Latin-1 cleanly.
3. **Deduplication:** Computes SHA-256 of extracted text so identical uploads reuse the existing indexed document instead of re-embedding.
4. **Chunking & Embedding:** Splits each page/section into overlapping chunks, embeds in batches using `gemini-embedding-001`, and updates the in-memory unit-normalized index.

---

## 18. Gemini Integration

`backend/gemini_service.py` implements `AIProvider` using a single shared `genai.Client(api_key=settings.gemini_api_key)`:

- **Fast Streaming Chat & RAG:** Uses `client.models.generate_content_stream(...)` with `models/gemini-3.1-flash-lite` for sub-second time-to-first-token responses.
- **Deep Reasoning Compatibility:** Supports `client.interactions.create(...)` if you configure `GEMINI_RAG_MODEL=models/gemini-4-hydrogen`.
- **Embeddings:** Uses `client.models.embed_content(...)` with `RETRIEVAL_DOCUMENT` at ingestion and `RETRIEVAL_QUERY` at query time.
- **Error Classification:** Cleanly maps `401/403` invalid API keys, `404` model errors, `429` rate limits, `503` transient overload, and request timeouts into readable messages without exposing secrets.

---

## 19. Deployment Guide

### Option A — Deploy Full-Stack on Vercel (Quick Demo / Serverless)

This repository includes `vercel.json` and `api/index.py` for direct Vercel deployment:

1. Import the `maya-ai` GitHub repository into Vercel (Root Directory: `.`).
2. Add the following **Environment Variables** in Vercel Project Settings (Server-Side):
   - `GEMINI_API_KEY` *(required — never expose to the browser)*
   - `GEMINI_FAST_MODEL=models/gemini-3.1-flash-lite`
   - `GEMINI_RAG_MODEL=models/gemini-3.1-flash-lite`
   - `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
   - `ENABLE_PERSONAL_KNOWLEDGE=false`
3. Deploy.

> **Important Serverless Persistence Note:** When `VERCEL=1` is detected, MAYA automatically stores `knowledge_base.json` and uploaded files in `/tmp/maya-ai` because Vercel's deployment filesystem is read-only. Serverless `/tmp` storage is ephemeral and may reset between cold starts.

### Option B — Recommended Production Architecture (Vercel Frontend + Persistent FastAPI Backend)

For persistent document storage across restarts and long-running uploads:

1. **Deploy FastAPI Backend** on a persistent Python host such as **Render**, **Railway**, or **Fly.io**:
   - Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - Mount a persistent disk and point `DATA_DIR` to it (e.g., `/var/data/maya`).
   - Set `GEMINI_API_KEY`, `ENABLE_PERSONAL_KNOWLEDGE=false`, and `CORS_ORIGINS=https://your-maya-frontend.vercel.app`.
2. **Deploy Frontend on Vercel:**
   - Set `window.MAYA_API_BASE_URL = "https://your-maya-api.onrender.com"` in `frontend/config.js` (or update the `/api/(.*)` rewrite destination in `vercel.json` to proxy to your backend HTTPS URL).

---

## 20. Security Practices

- **Server-Side Secrets Only:** `GEMINI_API_KEY` is read strictly on the FastAPI backend from `.env` or hosting environment variables; it is never sent to browser JavaScript.
- **Git Hygiene:** `.gitignore` excludes `.env`, `data/`, `uploads/`, `.venv/`, and `.vercel/` so secrets and private uploaded documents are never committed.
- **Upload Protection:** Filenames are sanitized to prevent directory traversal; extensions and file sizes are strictly validated before extraction.
- **HTTP Hardening:** FastAPI enforces configurable `CORSMiddleware` and security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).
- **Personal Knowledge Guard:** `ENABLE_PERSONAL_KNOWLEDGE` defaults to `false` in `.env.example` so personal profile context is never exposed in public deployments unless explicitly enabled.

---

## 21. Troubleshooting

| Issue | Solution |
| --- | --- |
| `GEMINI_API_KEY is missing or placeholder` | Add a valid Google AI Studio key to `.env` and restart the server. |
| `401 / 403 Authentication failed` | Verify your key in [Google AI Studio](https://aistudio.google.com/app/apikey) and ensure it has not been revoked. |
| `No readable text was found in this PDF` | The PDF is likely a scanned image without embedded text; convert/OCR it to searchable text first. |
| `File exceeds maximum allowed size` | Increase `MAX_UPLOAD_SIZE_MB` in `.env` (default `15`) or upload a smaller file. |
| CORS error when hosting frontend separately | Add your exact frontend origin (`https://...`) to `CORS_ORIGINS` on the backend. |

---

## 22. Future Improvements

- Persistent managed vector database adapter (e.g., PostgreSQL with `pgvector` or Qdrant) for multi-user cloud deployments.
- OCR support for scanned image-only PDFs.
- User authentication and per-user isolated document workspaces.
- Additional `AIProvider` implementations behind `backend/ai_provider.py`.

---

## 23. License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
