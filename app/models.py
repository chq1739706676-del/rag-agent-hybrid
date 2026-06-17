"""Pydantic request/response models for API endpoints."""

from typing import Optional

from pydantic import BaseModel, field_validator


class ChatRequest(BaseModel):
    """Request body for /chat endpoint."""

    provider: str
    model: str
    query: str
    history: list | None = None

    @field_validator("history")
    @classmethod
    def validate_history(cls, v: list | None) -> list | None:
        if v is None:
            return v
        for i, item in enumerate(v):
            if not isinstance(item, dict):
                raise ValueError(f"history[{i}] must be a dict")
            if "role" not in item or "content" not in item:
                raise ValueError(f"history[{i}] must contain 'role' and 'content'")
        return v


class SummarizeRequest(BaseModel):
    """Request body for /summarize endpoint."""

    provider: str
    model: str
    file: Optional[str] = None


class ChatResponse(BaseModel):
    """Response body for /chat endpoint."""

    query: str
    answer: str
    time_taken: float


class FileItem(BaseModel):
    """File info in listing response."""

    name: str
    size_bytes: int
    chunks: int
