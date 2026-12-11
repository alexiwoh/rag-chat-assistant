# RAG Chat Assistant

[![Run Tests](https://github.com/alexiwoh/rag-chat-assistant/actions/workflows/test.yaml/badge.svg)](https://github.com/alexiwoh/rag-chat-assistant/actions/workflows/test.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)

A containerized, privacy-first **Retrieval-Augmented Generation (RAG)** assistant with a web UI and JSON REST API. Built with **FastAPI**, **LangChain (LCEL)**, **ChromaDB**, **BM25 + Reciprocal Rank Fusion (RRF)**, and **Ollama** to ingest, index, and answer questions over local PDF documents with page-level citations — with zero paid APIs.

![RAG Chat Assistant UI Preview](docs/ui-preview.png)

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Ingestion Pipeline (Startup / Rebuild)"]
        PDF["PDF Documents<br/>(app/documents/)"] --> Parse["PyMuPDF Parser<br/>+ Metadata Extraction"]
        Parse --> Split["RecursiveCharacterTextSplitter<br/>(1024 chars, 256 overlap)"]
        Split --> Embed["HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
        Embed --> Chroma[("ChromaDB<br/>Persisted Vector Store")]
        Split --> BM25["BM25Okapi<br/>Sparse Index"]
        Chroma -. "Reload stored chunks" .-> BM25
    end

    subgraph Online["Online Query Pipeline"]
        User["User (Web UI / REST API)"] --> API["FastAPI<br/>(Session History + Validation)"]
        API --> Cache{"Normalized<br/>LRU Cache"}
        Cache -- "Hit" --> API
        Cache -- "Miss" --> Hybrid["HybridRetriever<br/>(Weighted RRF, k=60)"]
        Chroma --> Hybrid
        BM25 --> Hybrid
        Hybrid --> LCEL["LCEL Chain<br/>(Grounded Prompt + Ollama LLM)"]
        LCEL --> Cite["1-Indexed Source<br/>Citation Formatter"]
        Cite --> Cache
    end
```

---

## Features

- **100% Local Inference:** Powered by [Ollama](https://ollama.com/) (`mistral` by default) and local HuggingFace embeddings (`all-MiniLM-L6-v2`) — no external API keys or data egress.
- **Synchronized Hybrid Retrieval (RRF):** Combines dense vector search (ChromaDB) and sparse lexical search (BM25Okapi) over the **same chunked corpus** using weighted Reciprocal Rank Fusion ($k=60$).
- **Grounded Prompting & Citations:** Uses a composable LangChain Expression Language (LCEL) chain with strict refusal rules for out-of-context queries and grouped, 1-indexed page citations (`document.pdf (pages 1, 3)`).
- **Thread-Safe Normalized LRU Cache:** Caches normalized queries in memory to cut repeated query latency from seconds to milliseconds, exposing cache hit/miss stats via `/health`.
- **Web UI + Typed REST API:** Jinja2 chat interface with cookie-scoped per-session history alongside Pydantic-validated `/api/chat` and `/health` endpoints (interactive OpenAPI docs at `/docs`).
- **Evaluation Harness & CI:** Includes a curated evaluation dataset (`app/eval/`) for measuring Recall@k, MRR, refusal accuracy, and cache speedup, plus offline unit/API tests running in GitHub Actions.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web & API | [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Jinja2](https://jinja.palletsprojects.com/) |
| RAG Orchestration | [LangChain Core (LCEL)](https://python.langchain.com/), `langchain-chroma`, `langchain-huggingface`, `langchain-ollama` |
| Retrieval & Parsing | [ChromaDB](https://www.trychroma.com/), [PyMuPDF](https://pymupdf.readthedocs.io/), [rank-bm25](https://github.com/dorianbrown/rank_bm25) |
| Local LLM | [Ollama](https://ollama.com/) (configurable model, default `mistral`) |
| Containerization & CI | Docker (`python:3.11-slim`, non-root), Docker Compose, GitHub Actions, `pytest` |

---

## Getting Started

### Prerequisites

- [Docker](https://www.docker.com/products/docker-desktop/) (with Docker Compose v2)
- [Ollama](https://ollama.com/download) running locally

### Option 1: One-Command Docker Launch

```bash
git clone https://github.com/alexiwoh/rag-chat-assistant.git
cd rag-chat-assistant
./start-app
```

Open [http://localhost:8000](http://localhost:8000) for the chat UI or [http://localhost:8000/docs](http://localhost:8000/docs) for Swagger API docs.

```bash
# Stop containers (and the Ollama instance started by start-app)
./stop-app

# Remove persisted ChromaDB index and clean Docker resources (--rebuild forces no-cache image rebuild)
./clean-app
./clean-app --rebuild
```

### Option 2: Local Python Development (No Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements.txt -r app/requirements-dev.txt

# Ensure Ollama is running and has the configured model pulled
ollama pull mistral

# Start FastAPI
PYTHONPATH=app uvicorn main:app --app-dir app --reload --port 8000
```

### Adding Your Own PDFs

The repository ships with two small sample technical guides in `app/documents/` so you can try it immediately. To index your own documents:

1. Place your `.pdf` files in `app/documents/` (subfolders are supported).
2. Clear the persisted ChromaDB store and restart:

```bash
./clean-app && ./start-app
```

---

## Configuration

All runtime settings can be customized via environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `mistral` | Ollama model tag to use for generation |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`docker-compose.yml` sets `http://host.docker.internal:11434`) |
| `OLLAMA_TEMPERATURE` | `0.0` | Sampling temperature (`0.0` for deterministic QA) |
| `OLLAMA_NUM_CTX` | `4096` | Context window size in tokens |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence-Transformers embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1024` / `256` | Recursive character chunking window |
| `TOP_K_RETRIEVAL` | `3` | Chunks retrieved per query |
| `HYBRID_BM25_WEIGHT` / `HYBRID_VECTOR_WEIGHT` | `0.5` / `0.5` | RRF weights for sparse vs. dense retrievers |
| `CACHE_MAXSIZE` | `100` | Maximum cached QA pairs in memory |

---

## API Usage

```bash
# Health & index diagnostics
curl http://localhost:8000/health

# Ask a question via the JSON REST API
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Reciprocal Rank Fusion combine BM25 and dense retrieval?"}'
```

Example response:

```json
{
  "query": "How does Reciprocal Rank Fusion combine BM25 and dense retrieval?",
  "answer": "Reciprocal Rank Fusion (RRF) merges rankings from BM25 and dense vector search by summing weight_r / (k + rank_r(d)) with k=60, requiring no score calibration.",
  "sources": ["rag_architecture_guide.pdf (page 2)"],
  "cached": false
}
```

You can also append `?json=true` to `/` (`GET` or `POST`) to inspect raw session state for debugging, or see [`app/qa.http`](app/qa.http) for ready-to-run HTTP client requests.

---

## Testing & Evaluation

### Unit & Integration Tests

Tests inject a fake QA chain into the FastAPI app factory (`create_app(rag_service=...)`), so the entire suite runs offline in ~2.5 seconds with zero model downloads:

```bash
pytest -v
```

### RAG Evaluation Harness

Run the curated 12-question benchmark (`app/eval/eval_dataset.json`, 9 in-domain + 3 out-of-domain refusal queries):

```bash
# Offline BM25 baseline (no model downloads or Ollama needed)
python app/eval/evaluate_rag.py --bm25-only

# Full Hybrid RRF (BM25 + ChromaDB) retrieval benchmark
python app/eval/evaluate_rag.py --retrieval-only

# Full end-to-end benchmark including Ollama refusal accuracy & cache latency
python app/eval/evaluate_rag.py
```

Baseline retrieval results on the bundled sample corpus:

| Retriever | Queries | Recall@1 | Recall@3 | MRR | Median Latency |
|---|---:|---:|---:|---:|---:|
| BM25 (Sparse) | 9 | 100% | 100% | 1.000 | 0.23 ms |
| Hybrid RRF (BM25 + Dense) | 9 | 100% | 100% | 1.000 | 17.49 ms |

---

## Design Decisions & Tradeoffs

- **Weighted Reciprocal Rank Fusion over raw score blending:** Cosine similarity scores (bounded) and BM25 scores (unbounded) live on incompatible scales. RRF merges by rank ($\sum w_r / (60 + \text{rank}_r)$), avoiding fragile score normalization while capturing both semantic paraphrases and exact terms/numbers (e.g., port `11434`, `Q4_K_M`).
- **Synchronized chunked corpus for BM25 and ChromaDB:** Rather than re-parsing raw PDF pages on every startup for BM25 (which mismatched chunk granularity and risked overflowing the 4096-token context window), BM25 reconstructs the exact metadata-injected chunks persisted in ChromaDB.
- **Lazy FastAPI `lifespan` + dependency injection:** Loading embeddings, vector stores, and Ollama inside `lifespan` rather than at module import time keeps startup predictable and makes API tests fast, deterministic, and completely offline.
- **Per-session bounded history:** Chat history is stored per HTTP-only session cookie in an LRU-bounded `SessionHistoryStore` instead of a global list, preventing cross-user state leakage while capping memory usage.

---

## Project Structure

```text
.
├── .github/workflows/test.yaml   # GitHub Actions pytest CI
├── .env.example                  # Runtime environment variable reference
├── docker-compose.yml            # Container orchestration with Linux host-gateway support
├── start-app / stop-app / clean-app
├── docs/ui-preview.png           # Web UI screenshot
└── app/
    ├── Dockerfile                # Slim non-root Python 3.11 image (CPU-only PyTorch)
    ├── main.py                   # ASGI entrypoint
    ├── requirements.txt          # Pinned runtime dependencies
    ├── requirements-dev.txt      # Pinned test dependencies
    ├── documents/                # Sample PDF knowledge base
    ├── eval/                     # Retrieval & end-to-end RAG evaluation harness
    ├── pdf_bot/
    │   ├── config.py             # Environment-driven Settings dataclass
    │   ├── constants/prompts.py  # Grounded QA prompt template
    │   ├── core/                 # FastAPI app factory, lifespan, initialization
    │   └── helpers/              # PyMuPDF ingestion, RRF hybrid retriever, LCEL chain, LRU cache
    ├── static/styles.css
    ├── templates/chat.html
    └── tests/                    # FastAPI route & RAG pipeline unit tests
```

---

## License

This project is licensed under the [MIT License](LICENSE).
