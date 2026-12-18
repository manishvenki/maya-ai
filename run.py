"""Application launcher for Gemini RAG – Live Text Playground.

Usage:
    python run.py
    python run.py --reload
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from backend.config import ENV_PATH, settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Gemini RAG – Live Text Playground server."
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help=f"Host interface to bind (default: {settings.host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help=f"Port to listen on (default: {settings.port})",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for development.",
    )
    return parser.parse_args()


def main() -> int:
    if not ENV_PATH.exists():
        print(
            f"Warning: {Path(ENV_PATH).name} was not found. "
            "Copy .env.example to .env and set GEMINI_API_KEY before calling the API."
        )

    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("MAYA – Your Personal AI Knowledge Assistant")
    print(f"App URL:            {url}")
    print(f"AI Provider:        {settings.ai_provider.title()} ({settings.gemini_fast_model})")
    print(f"Document Upload:    PDF, DOCX, TXT (max {settings.max_upload_size_mb} MB)")
    print(
        f"Personal Knowledge: {'enabled' if settings.enable_personal_knowledge else 'disabled'}"
    )
    print("=" * 60)

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
