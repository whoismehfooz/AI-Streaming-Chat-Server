"""Shared conversation-domain constraints."""

from __future__ import annotations

from typing import Final, Literal, TypeAlias


MessageRole: TypeAlias = Literal["system", "user", "assistant"]
MESSAGE_ROLES: Final[frozenset[str]] = frozenset(
    {"system", "user", "assistant"}
)

# Public message-size policy. This is a character limit, not a model-token
# budget; context construction and provider token limits are enforced later
# by the chat/LLM layer.
MAX_MESSAGE_CONTENT_LENGTH: Final[int] = 32_000

__all__ = ["MAX_MESSAGE_CONTENT_LENGTH", "MESSAGE_ROLES", "MessageRole"]
