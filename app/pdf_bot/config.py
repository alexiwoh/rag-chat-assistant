"""Centralized, environment-driven application configuration."""

from dataclasses import dataclass, field
from pathlib import Path
import os

APP_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the RAG Chat Assistant."""

    # Paths
    base_dir: Path = APP_DIR
    documents_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DOCUMENTS_DIR", str(APP_DIR / "documents")))
    )
    chroma_db_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHROMA_DB_DIR", str(APP_DIR / "databases" / "chroma_db")))
    )
    templates_dir: Path = field(default_factory=lambda: APP_DIR / "templates")
    static_dir: Path = field(default_factory=lambda: APP_DIR / "static")

    # LLM / Ollama
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "mistral"))
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_temperature: float = field(default_factory=lambda: _env_float("OLLAMA_TEMPERATURE", 0.0))
    ollama_num_ctx: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_CTX", 4096))
    ollama_num_batch: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_BATCH", 32))
    ollama_num_thread: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_THREAD", 6))

    # Embeddings & Chunking
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    )
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1024))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 256))

    # Retrieval
    top_k_retrieval: int = field(default_factory=lambda: _env_int("TOP_K_RETRIEVAL", 6))
    max_sources_display: int = field(default_factory=lambda: _env_int("MAX_SOURCES_DISPLAY", 3))
    hybrid_bm25_weight: float = field(default_factory=lambda: _env_float("HYBRID_BM25_WEIGHT", 0.5))
    hybrid_vector_weight: float = field(default_factory=lambda: _env_float("HYBRID_VECTOR_WEIGHT", 0.5))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))

    # Chat & Cache
    max_input_length: int = field(default_factory=lambda: _env_int("MAX_INPUT_LENGTH", 2000))
    cache_maxsize: int = field(default_factory=lambda: _env_int("CACHE_MAXSIZE", 100))
    max_sessions: int = field(default_factory=lambda: _env_int("MAX_SESSIONS", 500))
    max_history_per_session: int = field(
        default_factory=lambda: _env_int("MAX_HISTORY_PER_SESSION", 50)
    )


def get_settings() -> Settings:
    """Build a Settings instance from the current environment."""
    return Settings()
