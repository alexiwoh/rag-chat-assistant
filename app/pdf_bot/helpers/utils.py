"""Input validation and source formatting utilities."""

from collections import OrderedDict
import re
from typing import Any, List, Optional, Set

CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(text: str) -> str:
    """
    Normalize and clean user-supplied text without corrupting natural language
    or double-escaping HTML (Jinja2 handles HTML escaping automatically).

    - Removes ASCII control characters and null bytes.
    - Collapses repeated whitespace and trims leading/trailing whitespace.
    """
    if not text:
        return ""

    cleaned = CONTROL_CHAR_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def validate_and_sanitize_query(raw_query: str, max_length: int = 2000) -> str:
    """
    Clean a user query and enforce input constraints (non-empty and max length).

    Args:
        raw_query: Raw user-entered question.
        max_length: Maximum allowed character count.

    Raises:
        ValueError: If the query is empty or exceeds ``max_length``.

    Returns:
        Normalized query string.
    """
    query = sanitize_text(raw_query)

    if not query:
        raise ValueError("Query cannot be empty.")
    if len(query) > max_length:
        raise ValueError(f"Query too long. Please limit to {max_length} characters.")

    return query


def build_source_strings(
    source_documents: List[Any], max_sources: int = 3
) -> List[str]:
    """
    Build a compact list of source citations grouped by document, preserving
    retrieval relevance order for documents and sorting page numbers ascending.

    PyMuPDFLoader stores 0-indexed ``page`` metadata; this helper displays
    1-indexed human-readable page numbers (unless ``page_number`` is already
    provided as 1-indexed).

    Example:
        ["guide.pdf (pages 1, 3)", "notes.pdf (page 2)"]
    """
    source_to_pages: "OrderedDict[str, Set[int]]" = OrderedDict()

    for doc in source_documents:
        metadata = getattr(doc, "metadata", {}) or {}
        source = str(metadata.get("source") or "unknown")

        if source not in source_to_pages:
            source_to_pages[source] = set()

        page_number: Optional[int] = metadata.get("page_number")
        if page_number is not None:
            source_to_pages[source].add(int(page_number))
        else:
            raw_page = metadata.get("page")
            if raw_page is not None:
                source_to_pages[source].add(int(raw_page) + 1)

    top_sources = list(source_to_pages.items())[:max_sources]

    formatted: List[str] = []
    for source, pages in top_sources:
        if pages:
            page_list = sorted(pages)
            label = "page" if len(page_list) == 1 else "pages"
            formatted.append(f"{source} ({label} {', '.join(map(str, page_list))})")
        else:
            formatted.append(source)

    return formatted
