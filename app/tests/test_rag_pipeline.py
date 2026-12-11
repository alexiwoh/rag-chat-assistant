"""Unit tests for ingestion, chunking, RRF hybrid retrieval, caching, and LCEL RAG chain."""

import asyncio
from pathlib import Path
from typing import List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.retrievers import BaseRetriever
import pytest

from pdf_bot.config import Settings
from pdf_bot.helpers.cache import QueryCache
from pdf_bot.helpers.chain import build_qa_chain, format_documents_for_context
from pdf_bot.helpers.embedding import (
    EmptyRetriever,
    HybridRetriever,
    find_all_pdfs,
    inject_metadata,
    load_vector_store,
    split_documents,
)
from pdf_bot.helpers.utils import (
    build_source_strings,
    sanitize_text,
    validate_and_sanitize_query,
)


class StaticRetriever(BaseRetriever):
    """Simple deterministic retriever returning a preset list of documents."""

    docs: List[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return list(self.docs)


def test_sanitize_and_validate_query():
    assert sanitize_text("  Hello\x00   world\n\t!  ") == "Hello world !"
    assert (
        validate_and_sanitize_query("How do I select and drop columns?")
        == "How do I select and drop columns?"
    )

    with pytest.raises(ValueError, match="empty"):
        validate_and_sanitize_query("   \t\n  ")

    with pytest.raises(ValueError, match="too long"):
        validate_and_sanitize_query("x" * 21, max_length=20)


def test_build_source_strings_formatting_and_ordering():
    docs = [
        Document(page_content="a", metadata={"source": "beta.pdf", "page": 2}),
        Document(page_content="b", metadata={"source": "beta.pdf", "page": 0}),
        Document(page_content="c", metadata={"source": "alpha.pdf", "page_number": 4}),
        Document(page_content="d", metadata={"source": "unpaged.pdf"}),
        Document(page_content="e", metadata={"source": "ignored.pdf", "page": 1}),
    ]
    sources = build_source_strings(docs, max_sources=3)
    assert sources == [
        "beta.pdf (pages 1, 3)",
        "alpha.pdf (page 4)",
        "unpaged.pdf",
    ]


def test_inject_metadata_and_split_documents():
    doc = Document(
        page_content="Paragraph one about RAG.\n\n" + ("Sentence about retrieval. " * 60),
        metadata={
            "source": "guide.pdf",
            "page": 0,
            "page_number": 1,
            "title": "RAG Guide",
            "author": "Test Author",
            "subject": "Retrieval",
        },
    )
    injected = inject_metadata(doc)
    assert "Title: RAG Guide" in injected
    assert "Author: Test Author" in injected
    assert "Subject: Retrieval" in injected

    chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all("Title: RAG Guide" in c.page_content for c in chunks)
    assert all(c.metadata["source"] == "guide.pdf" for c in chunks)
    assert split_documents([]) == []


def test_find_all_pdfs_reads_sample_corpus():
    sample_dir = Path(__file__).resolve().parent.parent / "documents"
    docs = find_all_pdfs(sample_dir)
    assert len(docs) >= 2
    sources = {d.metadata["source"] for d in docs}
    assert "rag_architecture_guide.pdf" in sources
    assert "local_llm_deployment.pdf" in sources
    assert all(d.metadata["page_number"] >= 1 for d in docs)
    assert find_all_pdfs(sample_dir / "does-not-exist") == []


def test_hybrid_retriever_rrf_ranking_and_deduplication():
    doc_both = Document(page_content="Shared best chunk", metadata={"source": "a.pdf", "page_number": 1})
    doc_bm25_only = Document(page_content="Keyword only chunk", metadata={"source": "b.pdf", "page_number": 1})
    doc_vec_only = Document(page_content="Semantic only chunk", metadata={"source": "c.pdf", "page_number": 2})

    bm25 = StaticRetriever(docs=[doc_bm25_only, doc_both])
    dense = StaticRetriever(docs=[doc_vec_only, doc_both])

    hybrid = HybridRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5], top_k=2, rrf_k=60)
    results = hybrid.invoke("test query")

    assert len(results) == 2
    # doc_both appears at rank 2 in both retrievers: 2 * (0.5 / 62) > 0.5 / 61
    assert results[0].page_content == "Shared best chunk"


def test_query_cache_normalization_and_eviction():
    cache = QueryCache(maxsize=2)
    calls = 0

    def compute(q: str) -> dict:
        nonlocal calls
        calls += 1
        return {"result": f"ans:{q}", "source_documents": []}

    r1 = asyncio.run(cache.get_or_compute("What is RAG?", compute))
    r2 = asyncio.run(cache.get_or_compute("  what   is rag? ", compute))
    assert r1 == r2
    assert calls == 1
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1

    cache.set("q2", {"result": "2"})
    cache.set("q3", {"result": "3"})  # evicts oldest entry
    assert cache.stats()["size"] == 2


def test_lcel_rag_chain_and_context_formatting():
    doc = Document(
        page_content="Ollama listens on port 11434 by default.",
        metadata={"source": "local_llm_deployment.pdf", "page_number": 1},
    )
    formatted = format_documents_for_context([doc])
    assert "[Source: local_llm_deployment.pdf, Page: 1]" in formatted

    llm = FakeListLLM(responses=["Ollama listens on port 11434 by default."])
    chain = build_qa_chain(llm=llm, retriever=StaticRetriever(docs=[doc]))
    output = chain.invoke("What port does Ollama use?")

    assert output["result"] == "Ollama listens on port 11434 by default."
    assert len(output["source_documents"]) == 1


def test_load_vector_store_handles_empty_documents_dir(tmp_path: Path):
    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    settings = Settings(documents_dir=empty_docs, chroma_db_dir=tmp_path / "chroma")

    retriever, count = load_vector_store(settings=settings, embedding_model=object())
    assert isinstance(retriever, EmptyRetriever)
    assert count == 0
    assert retriever.invoke("anything") == []


def test_bm25_document_retriever_ranks_relevant_chunk_first():
    from pdf_bot.helpers.embedding import BM25DocumentRetriever

    docs = [
        Document(page_content="Ollama listens on port 11434 by default.", metadata={"source": "llm.pdf", "page_number": 1}),
        Document(page_content="Reciprocal Rank Fusion combines dense and BM25 search.", metadata={"source": "rag.pdf", "page_number": 2}),
    ]
    retriever = BM25DocumentRetriever.from_documents(docs, k=2)
    ranked = retriever.invoke("What port does Ollama use (11434)?")
    assert ranked[0].metadata["source"] == "llm.pdf"
