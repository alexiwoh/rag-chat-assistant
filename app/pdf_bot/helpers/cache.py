"""Thread-safe in-memory LRU cache for RAG query results."""

from threading import Lock
from typing import Any, Callable, Dict, Optional

from cachetools import LRUCache
from starlette.concurrency import run_in_threadpool


class QueryCache:
    """Thread-safe LRU cache keyed by normalized query string."""

    def __init__(self, maxsize: int = 100) -> None:
        self._cache: LRUCache = LRUCache(maxsize=maxsize)
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _normalize_key(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        key = self._normalize_key(query)
        with self._lock:
            value = self._cache.get(key)
            if value is not None:
                self.hits += 1
            else:
                self.misses += 1
            return value

    def set(self, query: str, result: Dict[str, Any]) -> None:
        key = self._normalize_key(query)
        with self._lock:
            self._cache[key] = result

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": len(self._cache),
                "maxsize": self._cache.maxsize,
                "hits": self.hits,
                "misses": self.misses,
            }

    async def get_or_compute(
        self, query: str, compute_fn: Callable[[str], Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Return cached result or compute in a worker thread and store it."""
        cached = self.get(query)
        if cached is not None:
            return cached

        result = await run_in_threadpool(compute_fn, query)
        self.set(query, result)
        return result
