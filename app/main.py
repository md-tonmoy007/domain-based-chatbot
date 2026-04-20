from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes_documents import router as documents_router
from app.api.routes_ingestion import router as ingestion_router
from app.api.routes_query import router as query_router
from app.api.routes_health import router as health_router
from app.core.config import get_settings
from app.services.bootstrap import bootstrap_services


settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    bootstrap_services()
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(ingestion_router)
app.include_router(query_router)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": f"{settings.app_name} is running"}
