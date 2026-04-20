# RAG Chatbot Skeleton

This repository contains the initial FastAPI skeleton for a website-ingestion RAG service.

## What is included

- FastAPI app bootstrap and health endpoints
- Environment-driven configuration
- Clients for Qdrant, Firecrawl, and OpenAI
- Qdrant collection bootstrap for the two-layer retrieval design
- Dockerized application runtime, with optional local Qdrant
- A connectivity check script for validating external services

## Quick start

1. Copy `.env.example` to `.env` and fill in any API keys you have.
2. Create the virtual environment: `python3 -m venv .venv`
3. Install `uv` inside the venv, then sync dependencies:
   `./.venv/bin/python -m pip install uv`
   `./.venv/bin/uv sync`
4. Point `QDRANT_URL` and `QDRANT_API_KEY` at your cloud Qdrant instance.
5. Run service checks:
   `UV_CACHE_DIR=.uv-cache ./.venv/bin/uv run python scripts/check_services.py`
6. Start the API:
   `./.venv/bin/uv run uvicorn app.main:app --reload`

## Containers

- `docker compose up --build app` runs the FastAPI app container against your configured services
- `docker compose --profile local-db up -d qdrant` starts an optional local Qdrant instance
# domain-based-chatbot
