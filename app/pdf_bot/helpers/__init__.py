"""Helper utilities for RAG ingestion, retrieval, caching, LLM, and chat."""

from .cache import QueryCache
from .chain import RAGChain, build_qa_chain, format_documents_for_context
from .chat import RAGService, SessionHistoryStore
from .embedding import (
    BM25DocumentRetriever,
    EmptyRetriever,
    HybridRetriever,
    embed_and_store_documents,
    find_all_pdfs,
    get_embedding_model,
    get_vector_store,
    inject_metadata,
    is_chroma_db_valid,
    load_chunks_from_chroma,
    load_vector_store,
    split_documents,
)
from .llm import get_ollama_llm
from .utils import build_source_strings, sanitize_text, validate_and_sanitize_query

__all__ = [
    "QueryCache",
    "RAGChain",
    "build_qa_chain",
    "format_documents_for_context",
    "RAGService",
    "SessionHistoryStore",
    "BM25DocumentRetriever",
    "EmptyRetriever",
    "HybridRetriever",
    "embed_and_store_documents",
    "find_all_pdfs",
    "get_embedding_model",
    "get_vector_store",
    "inject_metadata",
    "is_chroma_db_valid",
    "load_chunks_from_chroma",
    "load_vector_store",
    "split_documents",
    "get_ollama_llm",
    "build_source_strings",
    "sanitize_text",
    "validate_and_sanitize_query",
]
