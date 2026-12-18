"""Vercel Python serverless entrypoint exporting the MAYA FastAPI application."""

from backend.main import app

__all__ = ["app"]
