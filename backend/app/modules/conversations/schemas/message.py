"""Pydantic schemas for conversation messages."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.constants import (
    MAX_MESSAGE_CONTENT_LENGTH,
    MessageRole,
)


class MessageCreate(BaseModel):
    """Public input for a user-authored message.

    The caller cannot choose the message role or conversation owner. Those
    values are assigned by the authenticated application service.
    """

    model_config = ConfigDict(extra="forbid")

    content: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_CONTENT_LENGTH,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be empty or whitespace.")
        return value


class MessageResponse(BaseModel):
    """Safe message representation."""

    model_config = ConfigDict(
        from_attributes=True,
        extra="forbid",
    )

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str
    created_at: datetime
    updated_at: datetime


class MessageListResponse(BaseModel):
    """Paginated message collection response."""

    model_config = ConfigDict(extra="forbid")

    items: list[MessageResponse]
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


__all__ = [
    "MessageCreate",
    "MessageListResponse",
    "MessageResponse",
]
