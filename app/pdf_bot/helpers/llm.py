"""Ollama LLM initialization helper."""

from langchain_ollama import OllamaLLM

from ..config import Settings, get_settings


def get_ollama_llm(settings: Settings | None = None) -> OllamaLLM:
    """
    Instantiate an OllamaLLM configured from environment settings.

    Note: ``num_ctx``, ``num_batch``, and ``num_thread`` are passed as top-level
    constructor arguments as required by ``langchain_ollama.OllamaLLM``.
    """
    cfg = settings or get_settings()
    return OllamaLLM(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        temperature=cfg.ollama_temperature,
        num_ctx=cfg.ollama_num_ctx,
        num_batch=cfg.ollama_num_batch,
        num_thread=cfg.ollama_num_thread,
    )
