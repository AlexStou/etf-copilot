"""Build the tools (and optionally the document index) from the configured databases."""

from __future__ import annotations

import logging

from sqlalchemy.engine import Engine

from etf_copilot.agent.llm import LlmConfigError, make_embedder
from etf_copilot.agent.tools import EtfTools
from etf_copilot.data.repository import MarketData
from etf_copilot.data.store import get_engine

log = logging.getLogger(__name__)


def load_document_index(engine: Engine):
    """The document index, or None if it isn't built or the embedding model isn't configured."""
    from etf_copilot.rag.store import DocumentIndex

    try:
        return DocumentIndex.load(engine, make_embedder())
    except (LookupError, LlmConfigError) as exc:
        log.info("Document search disabled: %s", exc)
        return None


def create_tools(engine: Engine | None = None, with_documents: bool = True) -> EtfTools:
    engine = engine or get_engine()
    docs = load_document_index(engine) if with_documents else None
    return EtfTools(MarketData.from_engine(engine), docs)
