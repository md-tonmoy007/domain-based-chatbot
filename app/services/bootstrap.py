import logging

from app.clients.keyword_index_client import KeywordIndexClient
from app.clients.qdrant_client import QdrantServiceClient


logger = logging.getLogger(__name__)


def bootstrap_services() -> None:
    try:
        qdrant = QdrantServiceClient()
        qdrant.ensure_collections()
        qdrant.ensure_pdf_collections()
    except Exception as exc:  # pragma: no cover - startup safety
        logger.warning(
            "Skipping Qdrant bootstrap during startup: %s: %s",
            type(exc).__name__,
            exc,
        )
    try:
        keyword_index = KeywordIndexClient()
        keyword_index.ensure_tables()
        keyword_index.ensure_pdf_tables()
    except Exception as exc:  # pragma: no cover - startup safety
        logger.warning(
            "Skipping keyword index bootstrap during startup: %s: %s",
            type(exc).__name__,
            exc,
        )
