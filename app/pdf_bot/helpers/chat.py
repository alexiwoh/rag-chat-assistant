"""Chat service, per-session history management, and request orchestration."""

import logging
from threading import Lock
from typing import Any, Dict, List, Optional
import uuid

from cachetools import LRUCache

from ..config import Settings, get_settings
from .cache import QueryCache
from .utils import build_source_strings, validate_and_sanitize_query

logger = logging.getLogger(__name__)


class SessionHistoryStore:
    """Thread-safe, bounded per-session chat history store."""

    def __init__(self, max_sessions: int = 500, max_messages_per_session: int = 50) -> None:
        self._sessions: LRUCache = LRUCache(maxsize=max_sessions)
        self._max_messages = max_messages_per_session
        self._lock = Lock()

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def append(self, session_id: str, exchange: Dict[str, Any]) -> List[Dict[str, Any]]:
        with self._lock:
            history = list(self._sessions.get(session_id, []))
            history.append(exchange)
            if len(history) > self._max_messages:
                history = history[-self._max_messages :]
            self._sessions[session_id] = history
            return list(history)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex


class RAGService:
    """High-level orchestration for query validation, caching, QA execution, and citations."""

    def __init__(
        self,
        qa_chain: Any,
        settings: Optional[Settings] = None,
        cache: Optional[QueryCache] = None,
        chunk_count: int = 0,
    ) -> None:
        self.qa_chain = qa_chain
        self.settings = settings or get_settings()
        self.cache = cache or QueryCache(maxsize=self.settings.cache_maxsize)
        self.chunk_count = chunk_count

    async def ask(self, raw_query: str) -> Dict[str, Any]:
        """Validate query, run cached or fresh RAG inference, and format citations."""
        query_clean = validate_and_sanitize_query(
            raw_query, max_length=self.settings.max_input_length
        )

        cache_hits_before = self.cache.stats()["hits"]
        result = await self.cache.get_or_compute(query_clean, self.qa_chain.invoke)
        cached = self.cache.stats()["hits"] > cache_hits_before

        answer = str(result.get("result", "")).strip()
        sources = build_source_strings(
            result.get("source_documents", []),
            max_sources=self.settings.max_sources_display,
        )

        if not sources:
            answer = (
                f"{answer}\n\nNote: No supporting document sources were retrieved."
                if answer
                else "No supporting document sources were retrieved."
            )

        return {
            "query": query_clean,
            "answer": answer,
            "sources": sources,
            "cached": cached,
        }
