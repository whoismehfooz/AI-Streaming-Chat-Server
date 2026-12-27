"""Application workflows for authenticated-session management.

Every session mutation and associated refresh-token revocation is committed in
one transaction. Mutations acquire locks in the shared security order:
user -> sessions -> refresh-token rows. Ownership is enforced by repository
queries, and public pagination is bounded to avoid unbounded response sizes.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import SessionRevocationReason
from app.exceptions.resources import SessionNotFoundException, UserNotFoundException
from app.modules.auth.models.session import AuthSession
from app.modules.auth.repositories.session_repository import SessionRepository
from app.modules.auth.repositories.token_repository import TokenRepository
from app.modules.auth.schemas.session import (
    GlobalSessionRevocationResponse,
    SessionListResponse,
    SessionResponse,
    SessionRevocationResponse,
)
from app.modules.users.repositories.user_repository import UserRepository


logger = logging.getLogger(__name__)
_MAX_SESSION_PAGE_SIZE = 100


class SessionService:
    """Manage only the authenticated user's own persisted sessions."""

    def __init__(self, session: AsyncSession) -> None:
        if session is None:
            raise ValueError("session is required.")
        self.session = session
        self.session_repository = SessionRepository(session)
        self.token_repository = TokenRepository(session)
        self.user_repository = UserRepository(session)

    @staticmethod
    def _utc_now(value: datetime | None = None) -> datetime:
        now = datetime.now(timezone.utc) if value is None else value
        if not isinstance(now, datetime):
            raise TypeError("now must be a datetime instance.")
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")
        return now.astimezone(timezone.utc)

    @staticmethod
    def _validate_uuid(value: uuid.UUID, *, field_name: str) -> None:
        if not isinstance(value, uuid.UUID):
            raise TypeError(f"{field_name} must be a UUID instance.")

    @staticmethod
    def _validate_pagination(*, limit: int, offset: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        if limit > _MAX_SESSION_PAGE_SIZE:
            raise ValueError(
                f"limit cannot exceed {_MAX_SESSION_PAGE_SIZE} sessions per page."
            )
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")

    async def _lock_user(self, user_id: uuid.UUID) -> None:
        """Acquire the user lock before any session/token row locks."""

        user = await self.user_repository.get_by_id_for_update(user_id)
        if user is None:
            raise UserNotFoundException()

    async def list_sessions(
        self,
        user_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        current_session_id: uuid.UUID | None = None,
    ) -> SessionListResponse:
        """Return paginated session history scoped to ``user_id``."""

        self._validate_uuid(user_id, field_name="user_id")
        if current_session_id is not None:
            self._validate_uuid(current_session_id, field_name="current_session_id")
        self._validate_pagination(limit=limit, offset=offset)

        sessions = await self.session_repository.list_by_user(
            user_id,
            limit=limit,
            offset=offset,
        )
        total_count = await self.session_repository.count_by_user(user_id)
        items = [
            SessionResponse.model_validate(auth_session).model_copy(
                update={"is_current": auth_session.id == current_session_id}
            )
            for auth_session in sessions
        ]
        return SessionListResponse(
            items=items,
            total_count=total_count,
            limit=limit,
            offset=offset,
        )

    async def revoke_session(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        *,
        now: datetime | None = None,
    ) -> SessionRevocationResponse:
        """Revoke one owned session and its refresh tokens atomically."""

        self._validate_uuid(user_id, field_name="user_id")
        self._validate_uuid(session_id, field_name="session_id")
        current_time = self._utc_now(now)

        try:
            # Match password-change and account-security lock ordering.
            await self._lock_user(user_id)
            auth_session = await self.session_repository.get_by_id_for_user_for_update(
                session_id=session_id,
                user_id=user_id,
            )
            if auth_session is None:
                raise SessionNotFoundException()

            was_revoked = auth_session.revoked_at is not None
            if not was_revoked:
                await self.session_repository.revoke(
                    auth_session,
                    reason=SessionRevocationReason.LOGOUT,
                    revoked_at=current_time,
                )

            await self.token_repository.revoke_refresh_tokens_for_session(
                auth_session.id,
                revoked_at=current_time,
            )

            if auth_session.revocation_reason is None or auth_session.revoked_at is None:
                raise RuntimeError("Session has an inconsistent revocation state.")

            response = SessionRevocationResponse(
                session_id=auth_session.id,
                revoked=not was_revoked,
                revoked_at=auth_session.revoked_at,
                reason=auth_session.revocation_reason,
            )
            await self.session.commit()
            return response

        except BaseException:
            await self._rollback_safely("single-session revocation")
            raise

    async def logout(
        self,
        user_id: uuid.UUID,
        current_session_id: uuid.UUID,
        *,
        now: datetime | None = None,
    ) -> SessionRevocationResponse:
        """Log out the current device by revoking its session and refresh tokens."""

        return await self.revoke_session(
            user_id=user_id,
            session_id=current_session_id,
            now=now,
        )

    async def revoke_all_sessions(
        self,
        user_id: uuid.UUID,
        *,
        now: datetime | None = None,
    ) -> GlobalSessionRevocationResponse:
        """Revoke every session and refresh credential for one user."""

        self._validate_uuid(user_id, field_name="user_id")
        current_time = self._utc_now(now)

        try:
            await self._lock_user(user_id)
            revoked_sessions = await self.session_repository.revoke_all_for_user(
                user_id,
                reason=SessionRevocationReason.LOGOUT,
                revoked_at=current_time,
            )
            await self.token_repository.revoke_refresh_tokens_for_user(
                user_id,
                revoked_at=current_time,
            )
            await self.session.commit()
            return GlobalSessionRevocationResponse(
                revoked_count=revoked_sessions,
            )

        except BaseException:
            await self._rollback_safely("global session revocation")
            raise

    async def _rollback_safely(self, operation: str) -> None:
        """Attempt rollback without masking the original failure."""

        try:
            await self.session.rollback()
        except BaseException:
            logger.exception("Database rollback failed during %s.", operation)


__all__ = ["SessionService"]
