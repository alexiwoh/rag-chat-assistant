"""FastAPI application factory, lifespan management, and route handlers."""

from contextlib import asynccontextmanager
import logging
from typing import Any, List, Optional

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..config import Settings, get_settings
from ..helpers.chat import RAGService, SessionHistoryStore
from .initialize import initialize_rag_service

logger = logging.getLogger(__name__)
SESSION_COOKIE_NAME = "rag_session_id"


class ChatRequest(BaseModel):
    """JSON payload for ``POST /api/chat``."""

    query: str = Field(..., min_length=1, description="User question for the document assistant.")


class ChatResponse(BaseModel):
    """JSON response for ``POST /api/chat``."""

    query: str
    answer: str
    sources: List[str]
    cached: bool = False


class HealthResponse(BaseModel):
    """JSON response for ``GET /health``."""

    status: str
    model: str
    indexed_chunks: int
    cache: dict


def _resolve_session_id(request: Request) -> tuple[str, bool]:
    existing = request.cookies.get(SESSION_COOKIE_NAME)
    if existing:
        return existing, False
    return SessionHistoryStore.new_session_id(), True


def create_app(
    rag_service: Optional[RAGService] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Accepts an optional ``rag_service`` for dependency injection in tests so
    tests run fast and offline without loading embedding models or Ollama.
    """
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.rag_service is None:
            app.state.rag_service = initialize_rag_service(cfg)
        yield

    app = FastAPI(
        title="RAG Chat Assistant",
        description="Local Retrieval-Augmented Generation assistant with hybrid search (ChromaDB + BM25 RRF) and Ollama.",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.rag_service = rag_service
    app.state.sessions = SessionHistoryStore(
        max_sessions=cfg.max_sessions,
        max_messages_per_session=cfg.max_history_per_session,
    )

    app.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")
    templates = Jinja2Templates(directory=str(cfg.templates_dir))

    def _get_service() -> RAGService:
        service = app.state.rag_service
        if service is None:
            service = initialize_rag_service(cfg)
            app.state.rag_service = service
        return service

    def _render_response(
        request: Request,
        session_id: str,
        is_new_session: bool,
        error: Optional[str] = None,
        status_code: int = 200,
    ) -> Response:
        payload = {
            "chat_history": app.state.sessions.get_history(session_id),
            "error": error,
        }
        if request.query_params.get("json") == "true":
            response: Response = JSONResponse(content=payload, status_code=status_code)
        else:
            response = templates.TemplateResponse(
                request,
                "chat.html",
                payload,
                status_code=status_code,
            )

        if is_new_session:
            response.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=session_id,
                httponly=True,
                samesite="lax",
            )
        return response

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        service = app.state.rag_service
        return HealthResponse(
            status="ok",
            model=cfg.ollama_model,
            indexed_chunks=service.chunk_count if service else 0,
            cache=service.cache.stats() if service else {"size": 0, "maxsize": cfg.cache_maxsize, "hits": 0, "misses": 0},
        )

    @app.post("/api/chat", response_model=ChatResponse, tags=["chat"])
    async def api_chat(payload: ChatRequest) -> ChatResponse:
        service = _get_service()
        try:
            result = await service.ask(payload.query)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during /api/chat inference")
            raise HTTPException(
                status_code=503,
                detail="Failed to generate a response. Ensure the local Ollama server is running.",
            ) from exc
        return ChatResponse(**result)

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    def serve_chat(request: Request) -> Response:
        session_id, is_new = _resolve_session_id(request)
        return _render_response(request, session_id, is_new)

    @app.post("/", response_class=HTMLResponse, tags=["ui"])
    async def handle_chat(request: Request, query: str = Form("")) -> Response:
        session_id, is_new = _resolve_session_id(request)
        service = _get_service()
        try:
            result = await service.ask(query)
            app.state.sessions.append(
                session_id,
                {
                    "user": result["query"],
                    "agent": result["answer"],
                    "sources": result["sources"],
                    "cached": result["cached"],
                },
            )
            return _render_response(request, session_id, is_new)
        except ValueError as exc:
            return _render_response(request, session_id, is_new, error=str(exc), status_code=400)
        except Exception:
            logger.exception("Unexpected error during chat inference")
            return _render_response(
                request,
                session_id,
                is_new,
                error="Unable to generate a response right now. Please check that Ollama is running.",
                status_code=503,
            )

    @app.post("/clear", tags=["ui"])
    def clear_chat(request: Request) -> Response:
        session_id, _ = _resolve_session_id(request)
        app.state.sessions.clear(session_id)
        return RedirectResponse(url="/", status_code=303)

    return app
