"""
Lightweight RAG evaluation harness measuring retrieval quality (Recall@1,
Recall@3, MRR) and optional end-to-end generation metrics (refusal accuracy,
citation rate, and uncached vs. cached latency).

Usage:
    # Fast retrieval-only benchmark (no Ollama server required):
    PYTHONPATH=app python app/eval/evaluate_rag.py --retrieval-only

    # Full end-to-end benchmark (requires local Ollama server):
    PYTHONPATH=app python app/eval/evaluate_rag.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from langchain_core.documents import Document

from pdf_bot.config import Settings
from pdf_bot.constants import REFUSAL_MESSAGE
from pdf_bot.core import initialize_rag_service
from pdf_bot.helpers.embedding import (
    BM25DocumentRetriever,
    find_all_pdfs,
    load_vector_store,
    split_documents,
)


def _is_match(doc: Document, expected_source: str, expected_page: int) -> bool:
    meta = doc.metadata or {}
    source_ok = meta.get("source") == expected_source
    page = meta.get("page_number")
    if page is None and meta.get("page") is not None:
        page = int(meta["page"]) + 1
    return source_ok and page == expected_page


def evaluate_retriever(name: str, retriever: Any, dataset: List[Dict[str, Any]]) -> Dict[str, float]:
    in_domain = [item for item in dataset if item["in_domain"]]
    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks: List[float] = []
    latencies_ms: List[float] = []

    for item in in_domain:
        start = time.perf_counter()
        docs = retriever.invoke(item["query"])
        latencies_ms.append((time.perf_counter() - start) * 1000)

        rank = None
        for idx, doc in enumerate(docs, start=1):
            if _is_match(doc, item["expected_source"], item["expected_page"]):
                rank = idx
                break

        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

    n = len(in_domain)
    return {
        "name": name,
        "queries": n,
        "recall_at_1": hits_at_1 / n if n else 0.0,
        "recall_at_3": hits_at_3 / n if n else 0.0,
        "mrr": sum(reciprocal_ranks) / n if n else 0.0,
        "median_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
    }


async def evaluate_end_to_end(dataset: List[Dict[str, Any]], settings: Settings) -> Dict[str, Any]:
    service = initialize_rag_service(settings=settings)
    in_domain = [item for item in dataset if item["in_domain"]]
    out_of_domain = [item for item in dataset if not item["in_domain"]]

    cited = 0
    keyword_hits = 0
    uncached_ms: List[float] = []
    cached_ms: List[float] = []

    for item in in_domain:
        t0 = time.perf_counter()
        res = await service.ask(item["query"])
        uncached_ms.append((time.perf_counter() - t0) * 1000)

        if any(item["expected_source"] in s for s in res["sources"]):
            cited += 1
        ans_lower = res["answer"].lower()
        if any(kw.lower() in ans_lower for kw in item["expected_keywords"]):
            keyword_hits += 1

        t1 = time.perf_counter()
        cached_res = await service.ask(item["query"])
        cached_ms.append((time.perf_counter() - t1) * 1000)
        assert cached_res["cached"] is True

    refusals = 0
    for item in out_of_domain:
        res = await service.ask(item["query"])
        if REFUSAL_MESSAGE.lower() in res["answer"].lower():
            refusals += 1

    return {
        "in_domain_queries": len(in_domain),
        "citation_accuracy": cited / len(in_domain) if in_domain else 0.0,
        "keyword_hit_rate": keyword_hits / len(in_domain) if in_domain else 0.0,
        "out_of_domain_queries": len(out_of_domain),
        "refusal_accuracy": refusals / len(out_of_domain) if out_of_domain else 0.0,
        "median_uncached_ms": statistics.median(uncached_ms) if uncached_ms else 0.0,
        "median_cached_ms": statistics.median(cached_ms) if cached_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and generation quality.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_dataset.json",
        help="Path to evaluation JSON dataset.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval metrics only (no Ollama LLM required).",
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Run offline BM25 retrieval evaluation without downloading HuggingFace embeddings.",
    )
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    settings = Settings()

    raw_docs = find_all_pdfs(settings.documents_dir)
    chunks = split_documents(raw_docs, settings.chunk_size, settings.chunk_overlap)
    k = min(settings.top_k_retrieval, len(chunks))

    bm25 = BM25DocumentRetriever.from_documents(chunks, k=k)

    rows = [evaluate_retriever("BM25 (Sparse)", bm25, dataset)]

    if not args.bm25_only:
        with tempfile.TemporaryDirectory() as tmp_dir:
            eval_settings = Settings(
                documents_dir=settings.documents_dir,
                chroma_db_dir=Path(tmp_dir) / "chroma_db",
            )
            hybrid, _ = load_vector_store(settings=eval_settings, force_rebuild=True)
            rows.append(evaluate_retriever("Hybrid RRF (BM25 + Dense)", hybrid, dataset))

    print("\n### Retrieval Evaluation\n")
    print("| Retriever | Queries | Recall@1 | Recall@3 | MRR | Median Latency |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['name']} | {row['queries']} | {row['recall_at_1']:.0%} | "
            f"{row['recall_at_3']:.0%} | {row['mrr']:.3f} | {row['median_ms']:.2f} ms |"
        )

    if not args.retrieval_only and not args.bm25_only:
        e2e = asyncio.run(evaluate_end_to_end(dataset, settings))
        print("\n### End-to-End Generation Evaluation\n")
        print(json.dumps(e2e, indent=2))


if __name__ == "__main__":
    main()
