"""Configuration: everything comes from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    embedding_backend: str
    embedding_model: str
    data_dir: Path
    index_dir: Path
    rag_top_k: int
    rag_min_score: float
    rag_rel_margin: float 
    weather_timeout_s: float
    weather_use_history: bool
    max_iterations: int
    log_level: str
    log_file: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        backend = os.getenv("EMBEDDING_BACKEND", "fastembed")
        # hashing vectors give lower cosine scores than a real model, so use a lower default cut-off
        default_min = "0.12" if backend == "hashing" else "0.30"
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            embedding_backend=backend,
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            data_dir=Path(os.getenv("DATA_DIR", ROOT / "data")),
            index_dir=Path(os.getenv("INDEX_DIR", ROOT / ".cache" / "index")),
            rag_top_k=int(os.getenv("RAG_TOP_K", "3")),
            rag_min_score=float(os.getenv("RAG_MIN_SCORE", default_min)),
                        rag_rel_margin=float(os.getenv("RAG_REL_MARGIN", "0.12")),
            weather_timeout_s=float(os.getenv("WEATHER_TIMEOUT_S", "8")),
            weather_use_history=os.getenv("WEATHER_USE_HISTORY", "true").lower() in {"1", "true", "yes", "on"},
            max_iterations=int(os.getenv("AGENT_MAX_ITERATIONS", "5")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            log_file=os.getenv("LOG_FILE", "logs/tripmate.jsonl") or None,
        )
