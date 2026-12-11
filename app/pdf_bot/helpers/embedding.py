"""PDF ingestion, chunking, vector persistence, and RRF hybrid retrieval."""

from functools import lru_cache
import logging
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ConfigDict, Field
import pymupdf
from rank_bm25 import BM25Okapi

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Lazily load and cache the HuggingFace embedding model."""
    logger.info("Loading HuggingFace embedding model: %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


class EmptyRetriever(BaseRetriever):
    """Fallback retriever used when no PDF documents are present."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return []


class BM25DocumentRetriever(BaseRetriever):
    """Sparse lexical retriever backed by rank_bm25 with punctuation-safe tokenization."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: List[Document]
    bm25: BM25Okapi
    k: int = 6

    @classmethod
    def from_documents(cls, documents: List[Document], k: int = 6) -> "BM25DocumentRetriever":
        if not documents:
            raise ValueError("Cannot build BM25DocumentRetriever from an empty document list.")
        tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
        return cls(documents=list(documents), bm25=BM25Okapi(tokenized_corpus), k=k)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )
        return [self.documents[i] for i in ranked_indices[: self.k]]


class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever combining multiple LangChain retrievers via weighted
    Reciprocal Rank Fusion (RRF).

    Score for document d across retrievers r:
        RRF(d) = sum_r (weight_r / (rrf_k + rank_r(d)))
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retrievers: List[BaseRetriever]
    weights: List[float] = Field(default_factory=lambda: [0.5, 0.5])
    top_k: int = 6
    rrf_k: int = 60

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        if len(self.retrievers) != len(self.weights):
            raise ValueError("retrievers and weights must have the same length.")

        fused_scores: Dict[str, float] = {}
        doc_by_key: Dict[str, Document] = {}

        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                key = self._doc_key(doc)
                doc_by_key.setdefault(key, doc)
                fused_scores[key] = fused_scores.get(key, 0.0) + (weight / (self.rrf_k + rank))

        ranked_keys = sorted(fused_scores, key=lambda k: fused_scores[k], reverse=True)
        return [doc_by_key[k] for k in ranked_keys[: self.top_k]]

    @staticmethod
    def _doc_key(doc: Document) -> str:
        source = doc.metadata.get("source", "")
        page = doc.metadata.get("page_number", doc.metadata.get("page", ""))
        return f"{source}::{page}::{doc.page_content}"


def find_all_pdfs(root_dir: str | Path) -> List[Document]:
    """
    Recursively discover PDF files and extract pages + metadata with PyMuPDF.

    Stores normalized metadata (source basename, 0-indexed page, 1-indexed
    page_number, title, author, subject, creation_date, mod_date) on each page.
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        logger.warning("Documents directory does not exist: %s", root_path)
        return []

    all_docs: List[Document] = []
    pdf_paths = sorted(
        p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )

    for full_path in pdf_paths:
        try:
            with pymupdf.open(full_path) as pdf:
                meta = pdf.metadata or {}
                page_docs: List[Document] = []
                for page_index, page in enumerate(pdf):
                    text = page.get_text("text").strip()
                    if not text:
                        continue
                    page_docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": full_path.name,
                                "page": page_index,
                                "page_number": page_index + 1,
                                "title": str(meta.get("title") or ""),
                                "author": str(meta.get("author") or ""),
                                "subject": str(meta.get("subject") or ""),
                                "creation_date": str(meta.get("creationDate") or ""),
                                "mod_date": str(meta.get("modDate") or ""),
                            },
                        )
                    )
        except Exception as exc:
            logger.warning("Failed to load PDF %s: %s", full_path.name, exc)
            continue

        logger.info("Loaded %d pages from %s", len(page_docs), full_path.name)
        all_docs.extend(page_docs)

    logger.info("Total PDF pages loaded: %d", len(all_docs))
    return all_docs


def inject_metadata(doc: Document) -> str:
    """Prefix select PDF metadata fields onto chunk text for richer retrieval context."""
    metadata = doc.metadata or {}
    metadata_lines: List[str] = []
    if metadata.get("title"):
        metadata_lines.append(f"Title: {metadata['title']}")
    if metadata.get("author"):
        metadata_lines.append(f"Author: {metadata['author']}")
    if metadata.get("subject"):
        metadata_lines.append(f"Subject: {metadata['subject']}")
    return "\n".join(metadata_lines + [doc.page_content])


def split_documents(
    documents: List[Document],
    chunk_size: int = 1024,
    chunk_overlap: int = 256,
) -> List[Document]:
    """Split pages into overlapping chunks and inject document metadata."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split %d pages into %d chunks", len(documents), len(chunks))

    return [
        Document(page_content=inject_metadata(chunk), metadata=dict(chunk.metadata))
        for chunk in chunks
    ]


def embed_and_store_documents(
    split_docs: List[Document],
    persist_directory: str | Path,
    embedding_model: Optional[Embeddings] = None,
) -> Chroma:
    """Embed chunked documents and persist them into ChromaDB."""
    embeddings = embedding_model or get_embedding_model()
    persist_path = str(persist_directory)
    os.makedirs(persist_path, exist_ok=True)
    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=persist_path,
    )
    logger.info("Persisted %d chunks into ChromaDB at %s", len(split_docs), persist_path)
    return vector_db


def is_chroma_db_valid(path: str | Path) -> bool:
    """Return True if a persisted ChromaDB store appears to exist at ``path``."""
    db_path = Path(path)
    if not db_path.exists():
        return False

    valid_suffixes = {".bin", ".pkl", ".parquet", ".sqlite3"}
    return any(
        p.is_file() and p.suffix.lower() in valid_suffixes for p in db_path.rglob("*")
    )


def load_chunks_from_chroma(vector_db: Chroma) -> List[Document]:
    """Reconstruct chunked Documents stored in ChromaDB so BM25 indexes identical chunks."""
    stored = vector_db.get(include=["documents", "metadatas"])
    texts = stored.get("documents") or []
    metadatas = stored.get("metadatas") or [{} for _ in texts]
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]


def get_vector_store(
    settings: Optional[Settings] = None,
    force_rebuild: bool = False,
    embedding_model: Optional[Embeddings] = None,
) -> Tuple[Optional[Chroma], List[Document]]:
    """
    Load an existing ChromaDB store (and its stored chunks) or build it from PDFs.

    Returns ``(None, [])`` cleanly if no PDFs exist in ``documents_dir``.
    """
    cfg = settings or get_settings()
    embeddings = embedding_model or get_embedding_model(cfg.embedding_model_name)

    if not force_rebuild and is_chroma_db_valid(cfg.chroma_db_dir):
        logger.info("Loading existing ChromaDB store from %s", cfg.chroma_db_dir)
        vector_db = Chroma(
            persist_directory=str(cfg.chroma_db_dir),
            embedding_function=embeddings,
        )
        chunks = load_chunks_from_chroma(vector_db)
        if chunks:
            return vector_db, chunks
        logger.warning("Persisted ChromaDB at %s was empty; rebuilding from PDFs", cfg.chroma_db_dir)

    raw_docs = find_all_pdfs(cfg.documents_dir)
    if not raw_docs:
        logger.warning("No PDF documents found in %s", cfg.documents_dir)
        return None, []

    split_docs = split_documents(
        raw_docs,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    vector_db = embed_and_store_documents(
        split_docs,
        persist_directory=cfg.chroma_db_dir,
        embedding_model=embeddings,
    )
    return vector_db, split_docs


def load_vector_store(
    settings: Optional[Settings] = None,
    force_rebuild: bool = False,
    embedding_model: Optional[Embeddings] = None,
) -> Tuple[BaseRetriever, int]:
    """
    Build a hybrid RRF retriever combining dense ChromaDB similarity search
    and sparse BM25 keyword search over the exact same chunked corpus.
    """
    cfg = settings or get_settings()
    vector_db, chunks = get_vector_store(
        settings=cfg,
        force_rebuild=force_rebuild,
        embedding_model=embedding_model,
    )

    if vector_db is None or not chunks:
        return EmptyRetriever(), 0

    k = min(cfg.top_k_retrieval, len(chunks))

    similarity_retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    bm25_retriever = BM25DocumentRetriever.from_documents(chunks, k=k)

    hybrid_retriever = HybridRetriever(
        retrievers=[bm25_retriever, similarity_retriever],
        weights=[cfg.hybrid_bm25_weight, cfg.hybrid_vector_weight],
        top_k=k,
        rrf_k=cfg.rrf_k,
    )
    return hybrid_retriever, len(chunks)
