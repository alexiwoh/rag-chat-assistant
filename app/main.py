"""ASGI entrypoint for the RAG Chat Assistant."""

import logging

from pdf_bot.core import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = create_app()
