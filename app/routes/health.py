"""Health check and meta info endpoints."""

from fastapi import APIRouter

import config

router = APIRouter(tags=["meta"])


@router.get("/health")
def health() -> dict:
    """Service health check."""
    return {"status": "ok"}


@router.get("/models")
def list_models() -> dict:
    """Return available providers and models for the frontend."""
    models = {
        provider: list(models.keys())
        for provider, models in config.MODELS.items()
    }
    return {"models": models}
