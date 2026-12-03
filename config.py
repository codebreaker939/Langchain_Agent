"""Small, standard-library configuration for the research agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    pdf_dir: Path
    embedding_model: str


@lru_cache
def get_settings() -> Settings:
    """Read settings from .env (or environment variables) once per process."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY must be set in .env or the environment.")
    return Settings(
        groq_api_key=api_key,
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        pdf_dir=Path(os.getenv("PDF_DIR", "pdfs")),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )
