"""Persistence operations for conversation messages.

The repository owns SQL construction, persistence validation, and flushing.
It never commits or rolls back. Transaction boundaries and user-facing
not-found behavior belong to the application service.

User-scoped queries always include conversation ownership in SQL. Mutation
workflows should lock the parent conversation before changing its messages;
that parent row is the serialization point shared with conversation deletion
and message creation.
"""

from __future__ import annotations

import uuid

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    MAX_MESSAGE_CONTENT_LENGTH,
    MESSAGE_ROLES,
)
from app.modules.conversations.models.conversation import Conversation
from app.modules.conversations.models.message import Message


class MessageRepository:
    """Database access for messages within conversations."""

    def __init__(self, session: AsyncSession) -> None:
        if session is None:
            raise ValueError("session is required.")
        self.session = session

    @staticmethod
    def _validate_uuid(value: uuid.UUID, *, field_name: str) -> None:
        if not isinstance(value, uuid.UUID):
            raise TypeError(f"{field_name} must be a UUID instance.")

    @staticmethod
    def _validate_pagination(*, limit: int, offset: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")

    @staticmethod
    def _validate_role(role: str) -> None:
        if not isinstance(role, str) or role not in MESSAGE_ROLES:
            raise ValueError("role must be system, user, or assistant.")

    @staticmethod
    def _validate_content(content: str) -> None:
        if not isinstance(content, str):
            raise TypeError("content must be a string.")
        if not content.strip():
            raise ValueError("content cannot be empty or whitespace.")
        if len(content) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError(
                "content cannot exceed "
                f"{MAX_MESSAGE_CONTENT_LENGTH} characters."
            )

    async def create(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
    ) -> Message:
        """Create and flush a message.

        This persistence method does not establish ownership. User-facing
        callers must first obtain the conversation through an ownership-scoped
        repository query, with a row lock for write operations.
        """
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_role(role)
        self._validate_content(content)

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )
        self.session.add(message)
        await self.session.flush()
        return message

    async def get_by_id(self, message_id: uuid.UUID) -> Message | None:
        """Fetch by primary key for trusted internal workflows only."""
        self._validate_uuid(message_id, field_name="message_id")
        result = await self.session.execute(
            select(Message).where(Message.id == message_id)
        )
        return result.scalar_one_or_none()

    async def get_by_id_for_user(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Message | None:
        """Fetch a message only when its parent conversation belongs to user."""
        self._validate_uuid(message_id, field_name="message_id")
        self._validate_uuid(user_id, field_name="user_id")

        statement = (
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.id == message_id,
                Conversation.user_id == user_id,
            )
        )
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_id_for_user_for_update(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Message | None:
        """Fetch a message through its owner and lock its parent conversation.

        The lock intentionally targets ``Conversation`` rather than the joined
        message row. All message mutations must acquire this same parent lock,
        which serializes them against each other and against conversation
        deletion. The ownership predicate is part of the SQL statement.
        """
        self._validate_uuid(message_id, field_name="message_id")
        self._validate_uuid(user_id, field_name="user_id")

        statement = (
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.id == message_id,
                Conversation.user_id == user_id,
            )
            .with_for_update(of=Conversation)
            .execution_options(populate_existing=True)
        )
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def list_by_conversation(
        self,
        conversation_id: uuid.UUID,
        limit: int,
        offset: int,
    ) -> list[Message]:
        """List messages for trusted internal workflows only."""
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_pagination(limit=limit, offset=offset)

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def list_by_conversation_for_user(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int,
        offset: int,
    ) -> list[Message]:
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_pagination(limit=limit, offset=offset)

        statement = (
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
            .order_by(Message.created_at.asc(), Message.id.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def list_recent_by_conversation(
        self,
        conversation_id: uuid.UUID,
        limit: int,
    ) -> list[Message]:
        """Return the latest messages in chronological display order.

        The database reads newest-first to use the bounded index scan; the
        result is reversed in memory so callers receive oldest-to-newest order.
        """
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_limit(limit)

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )
        result = await self.session.execute(statement)
        messages = list(result.scalars().all())
        messages.reverse()
        return messages

    async def list_recent_by_conversation_for_user(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int,
    ) -> list[Message]:
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_limit(limit)

        statement = (
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )
        result = await self.session.execute(statement)
        messages = list(result.scalars().all())
        messages.reverse()
        return messages

    async def update(
        self,
        message: Message,
        content: str,
    ) -> Message:
        """Update the content of a message already loaded in this unit of work.

        Ownership and editable-role rules belong to the application service.
        The caller must hold the parent conversation lock before calling this
        method. The repository flushes but never commits or rolls back.
        """
        if not isinstance(message, Message):
            raise TypeError("message must be a Message instance.")
        self._validate_content(content)

        message.content = content
        await self.session.flush()
        return message

    async def delete_messages_after(self, message: Message) -> None:
        """Delete every later message in the same conversation and flush.

        Message ordering matches the repository's chronological ordering:
        ``created_at`` first and ``id`` as a deterministic tie-breaker. This
        invalidates the old conversation tail after an edited user message,
        allowing the application orchestration layer to generate a fresh
        assistant response from the edited prompt.

        The caller must hold the parent conversation lock. This method does
        not commit or roll back.
        """
        if not isinstance(message, Message):
            raise TypeError("message must be a Message instance.")

        self._validate_uuid(message.id, field_name="message.id")
        self._validate_uuid(
            message.conversation_id,
            field_name="message.conversation_id",
        )
        if message.created_at is None:
            raise ValueError("message must be persisted before deleting its tail.")

        later_message_order = or_(
            Message.created_at > message.created_at,
            and_(
                Message.created_at == message.created_at,
                Message.id > message.id,
            ),
        )

        statement = (
            delete(Message)
            .where(
                Message.conversation_id == message.conversation_id,
                later_message_order,
            )
            .execution_options(synchronize_session="fetch")
        )
        await self.session.execute(statement)
        await self.session.flush()

    async def delete(self, message: Message) -> None:
        """Delete and flush a message already loaded in the current unit of work."""
        if not isinstance(message, Message):
            raise TypeError("message must be a Message instance.")
        await self.session.delete(message)
        await self.session.flush()


__all__ = ["MessageRepository"]
