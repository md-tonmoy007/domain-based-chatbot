from fastapi import APIRouter

from app.services.health import gather_health
from app.schemas.health import HealthResponse


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return await gather_health()
