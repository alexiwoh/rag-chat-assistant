"""Lazy initialization of the RAG pipeline components."""

import logging
from typing import Optional

from ..config import Settings, get_settings
from ..helpers.cache import QueryCache
from ..helpers.chain import build_qa_chain
from ..helpers.chat import RAGService
from ..helpers.embedding import load_vector_store
from ..helpers.llm import get_ollama_llm

logger = logging.getLogger(__name__)


def initialize_rag_service(settings: Optional[Settings] = None) -> RAGService:
    """
    Build and wire the retriever, local Ollama LLM, LCEL chain, and LRU cache.

    Intended to be invoked during FastAPI lifespan startup rather than at
    module import time.
    """
    cfg = settings or get_settings()
    logger.info(
        "Initializing RAG service (model=%s, docs=%s)",
        cfg.ollama_model,
        cfg.documents_dir,
    )
    retriever, chunk_count = load_vector_store(settings=cfg)
    llm = get_ollama_llm(settings=cfg)
    qa_chain = build_qa_chain(llm, retriever)
    cache = QueryCache(maxsize=cfg.cache_maxsize)
    return RAGService(qa_chain=qa_chain, settings=cfg, cache=cache, chunk_count=chunk_count)
