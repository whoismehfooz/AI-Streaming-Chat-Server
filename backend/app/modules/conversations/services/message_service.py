"""Application-level message operations with strict conversation ownership.

Every message mutation first locks its parent conversation. This makes the
conversation row the shared serialization point for message creation,
updating, deletion, and conversation deletion. Read operations remain
ownership-scoped without unnecessary row locks.
"""

from __future__ import annotations

import logging
import uuid

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import MAX_MESSAGE_CONTENT_LENGTH
from app.exceptions.resources import (
    ConversationNotFoundException,
    MessageNotFoundException,
)
from app.modules.conversations.models.conversation import Conversation
from app.modules.conversations.models.message import Message
from app.modules.conversations.repositories.conversation_repository import (
    ConversationRepository,
)
from app.modules.conversations.repositories.message_repository import (
    MessageRepository,
)


logger = logging.getLogger(__name__)

_USER_MESSAGE_ROLE = "user"
_ASSISTANT_MESSAGE_ROLE = "assistant"


class MessageService:
    """Coordinate message persistence and owner-scoped conversation access."""

    def __init__(self, session: AsyncSession) -> None:
        if session is None:
            raise ValueError("session is required.")
        self.session = session
        self.repository = MessageRepository(session)
        self.conversation_repository = ConversationRepository(session)

    async def _rollback_if_owned(self, *, commit: bool, operation: str) -> None:
        """Best-effort rollback without masking the original operation error."""
        if not commit:
            return
        try:
            await self.session.rollback()
        except BaseException as rollback_error:
            logger.error(
                "Database rollback failed during %s (rollback_error_type=%s).",
                operation,
                type(rollback_error).__name__,
            )

    @staticmethod
    def _validate_uuid(value: uuid.UUID, *, field_name: str) -> None:
        if not isinstance(value, uuid.UUID):
            raise TypeError(f"{field_name} must be a UUID instance.")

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

    async def _get_owned_conversation(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Conversation:
        if for_update:
            conversation = (
                await self.conversation_repository.get_by_id_for_user_for_update(
                    conversation_id=conversation_id,
                    user_id=user_id,
                )
            )
        else:
            conversation = await self.conversation_repository.get_by_id_for_user(
                conversation_id=conversation_id,
                user_id=user_id,
            )

        if conversation is None:
            raise ConversationNotFoundException()
        return conversation

    async def _finish_write(
        self,
        message: Message,
        *,
        commit: bool,
    ) -> Message:
        if commit:
            await self.session.commit()
            await self.session.refresh(message)
        return message

    async def create_message(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        content: str,
        *,
        commit: bool = True,
    ) -> Message:
        """Create a user message after locking and verifying its conversation."""
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_content(content)

        try:
            conversation = await self._get_owned_conversation(
                conversation_id=conversation_id,
                user_id=user_id,
                for_update=True,
            )
            conversation.updated_at = func.now()

            message = await self.repository.create(
                conversation_id=conversation_id,
                role=_USER_MESSAGE_ROLE,
                content=content,
            )
            return await self._finish_write(message, commit=commit)
        except BaseException:
            await self._rollback_if_owned(
                commit=commit,
                operation="user message creation",
            )
            raise

    async def create_assistant_message(
        self,
        conversation_id: uuid.UUID,
        content: str,
        *,
        user_id: uuid.UUID,
        commit: bool = True,
    ) -> Message:
        """Persist an assistant response within the authenticated owner's chat.

        ``user_id`` is mandatory. Assistant role is assigned by this trusted
        service method and cannot be selected through the public message input.
        """
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_content(content)

        try:
            conversation = await self._get_owned_conversation(
                conversation_id=conversation_id,
                user_id=user_id,
                for_update=True,
            )
            conversation.updated_at = func.now()

            message = await self.repository.create(
                conversation_id=conversation_id,
                role=_ASSISTANT_MESSAGE_ROLE,
                content=content,
            )
            return await self._finish_write(message, commit=commit)
        except BaseException:
            await self._rollback_if_owned(
                commit=commit,
                operation="assistant message creation",
            )
            raise

    async def get_message(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Message:
        self._validate_uuid(message_id, field_name="message_id")
        self._validate_uuid(user_id, field_name="user_id")

        message = await self.repository.get_by_id_for_user(
            message_id=message_id,
            user_id=user_id,
        )
        if message is None:
            raise MessageNotFoundException()
        return message

    async def list_messages(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int,
        offset: int,
    ) -> list[Message]:
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_pagination(limit=limit, offset=offset)

        await self._get_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        return await self.repository.list_by_conversation_for_user(
            conversation_id=conversation_id,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    async def list_recent_messages(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int,
    ) -> list[Message]:
        self._validate_uuid(conversation_id, field_name="conversation_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_limit(limit)

        await self._get_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        return await self.repository.list_recent_by_conversation_for_user(
            conversation_id=conversation_id,
            user_id=user_id,
            limit=limit,
        )

    async def update_message(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
        content: str,
        *,
        commit: bool = True,
    ) -> Message:
        """Edit an owned user message and invalidate its obsolete conversation tail.

        Only user-authored messages are editable. Assistant and system messages
        are immutable through this operation.

        The parent conversation is locked before the message is re-read and
        changed. All messages after the edited message are deleted in the same
        transaction, because their contents and assistant responses belong to
        the old prompt history. The caller's LLM orchestration flow must create
        the new assistant response after this operation succeeds.

        Editing an earlier user message therefore truncates the linear
        conversation from that point onward. This implementation intentionally
        does not maintain separate conversation branches or message versions.
        """
        self._validate_uuid(message_id, field_name="message_id")
        self._validate_uuid(user_id, field_name="user_id")
        self._validate_content(content)

        try:
            # Lock the parent conversation through an ownership-scoped query.
            # This serializes the edit with message creation/deletion and
            # conversation deletion.
            locked_message = await self.repository.get_by_id_for_user_for_update(
                message_id=message_id,
                user_id=user_id,
            )
            if locked_message is None:
                raise MessageNotFoundException()

            # Re-read after acquiring the parent lock. A concurrent transaction
            # may have deleted the message while this transaction was waiting.
            message = await self.repository.get_by_id_for_user(
                message_id=message_id,
                user_id=user_id,
            )
            if message is None:
                raise MessageNotFoundException()

            if message.role != _USER_MESSAGE_ROLE:
                raise ValueError("Only user messages can be edited.")

            # A no-op edit must not erase valid subsequent conversation history.
            if message.content == content:
                return await self._finish_write(message, commit=commit)

            conversation = await self._get_owned_conversation(
                conversation_id=message.conversation_id,
                user_id=user_id,
            )

            # Remove the old assistant response and all later turns before the
            # edited prompt is used to generate a replacement response.
            await self.repository.delete_messages_after(message)

            conversation.updated_at = func.now()
            updated_message = await self.repository.update(
                message=message,
                content=content,
            )
            return await self._finish_write(updated_message, commit=commit)
        except BaseException:
            await self._rollback_if_owned(
                commit=commit,
                operation="message update",
            )
            raise

    async def delete_message(
        self,
        message_id: uuid.UUID,
        user_id: uuid.UUID,
        *,
        commit: bool = True,
    ) -> None:
        self._validate_uuid(message_id, field_name="message_id")
        self._validate_uuid(user_id, field_name="user_id")

        try:
            # This ownership-scoped query locks the parent Conversation row.
            # All message mutations and conversation deletion use that same
            # lock, so the child operation is serialized with parent deletion.
            locked_message = await self.repository.get_by_id_for_user_for_update(
                message_id=message_id,
                user_id=user_id,
            )
            if locked_message is None:
                raise MessageNotFoundException()

            # The first SELECT may have waited for another transaction holding
            # the parent lock. Re-read in a fresh READ COMMITTED statement so a
            # message deleted by that transaction is not acted on from a stale
            # pre-wait snapshot.
            message = await self.repository.get_by_id_for_user(
                message_id=message_id,
                user_id=user_id,
            )
            if message is None:
                raise MessageNotFoundException()

            conversation = await self._get_owned_conversation(
                conversation_id=message.conversation_id,
                user_id=user_id,
            )
            conversation.updated_at = func.now()

            await self.repository.delete(message)
            if commit:
                await self.session.commit()
        except BaseException:
            await self._rollback_if_owned(
                commit=commit,
                operation="message deletion",
            )
            raise


__all__ = ["MessageService"]
