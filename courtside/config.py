"""Settings read from the environment (and an optional .env file)."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def db_path() -> Path:
    """Location of the DuckDB warehouse file."""
    p = Path(os.environ.get("COURTSIDE_DB", ROOT / "data" / "courtside.duckdb"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def gemini_model() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def has_gemini_key() -> bool:
    return bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
