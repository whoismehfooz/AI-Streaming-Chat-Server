"""Password change and password-reset application workflows.

Only opaque token digests are persisted. Reset tokens are single-use and
committed before provider delivery. Password changes and successful resets
revoke all existing sessions, refresh credentials, outstanding reset tokens
and pending email-change tokens in the same database transaction as the
password update.

Argon2 work is delegated to worker threads and is never performed while a
user/token row lock is held. Password-reset confirmation first performs an
unlocked preflight read, releases the read transaction, performs Argon2 work,
then reacquires locks in the repository's established user-before-token order
and revalidates all security-sensitive state before committing.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.enums import SessionRevocationReason
from app.core.security import (
    generate_secure_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.exceptions.authentication import (
    AccountInactiveException,
    ExpiredPasswordResetTokenException,
    InvalidPasswordException,
    InvalidPasswordResetTokenException,
    PasswordPolicyViolationException,
    UsedPasswordResetTokenException,
)
from app.exceptions.resources import UserNotFoundException
from app.modules.auth.models.password_reset_token import PasswordResetToken
from app.modules.auth.repositories.session_repository import SessionRepository
from app.modules.auth.repositories.token_repository import TokenRepository
from app.modules.auth.schemas.password import (
    PasswordChangeRequest,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    PasswordResetRequestResponse,
)
from app.modules.auth.services.rate_limit_service import (
    AuthenticationRateLimiter,
    AuthenticationRateLimitOperation,
)
from app.modules.users.models.user import User
from app.modules.users.repositories.user_repository import UserRepository


logger = logging.getLogger(__name__)
_MAX_PASSWORD_REVALIDATION_ATTEMPTS = 3


class PasswordResetEmailSender(Protocol):
    """Provider-neutral password-reset email contract."""

    async def send_password_reset_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        """Deliver a reset link containing the one-time raw token."""
        ...


class PasswordService:
    """Change account passwords and manage password-recovery credentials."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        email_sender: PasswordResetEmailSender,
        rate_limiter: AuthenticationRateLimiter | None = None,
    ) -> None:
        if session is None:
            raise ValueError("session is required.")
        if email_sender is None:
            raise ValueError("email_sender is required.")

        self.session = session
        self.user_repository = UserRepository(session)
        self.token_repository = TokenRepository(session)
        self.session_repository = SessionRepository(session)
        self.email_sender = email_sender
        self.rate_limiter = rate_limiter or AuthenticationRateLimiter()

    @staticmethod
    def _utc_now(value: datetime | None = None) -> datetime:
        now = datetime.now(timezone.utc) if value is None else value
        if not isinstance(now, datetime):
            raise TypeError("now must be a datetime instance.")
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware.")
        return now.astimezone(timezone.utc)

    @staticmethod
    def _normalize_email(email: str) -> str:
        if not isinstance(email, str):
            raise TypeError("email must be a string.")
        normalized = email.strip().lower()
        if not normalized:
            raise ValueError("email cannot be empty.")
        if len(normalized) > 320:
            raise ValueError("email cannot exceed 320 characters.")
        return normalized

    async def _get_user_for_update(self, user_id: uuid.UUID) -> User:
        """Lock and refresh the account row using the supplied repository model."""

        user = await self.user_repository.get_by_id_for_update(user_id)
        if user is None:
            raise UserNotFoundException()
        return user

    async def _revoke_user_credentials(
        self,
        user_id: uuid.UUID,
        *,
        reason: SessionRevocationReason,
        now: datetime,
    ) -> None:
        """Revoke all credentials in the password-update transaction.

        The caller holds the user row lock. Repository operations follow the
        established lock order: user, sessions, then token rows. Signup
        verification tokens remain valid so an unverified account can still
        complete initial verification.
        """

        await self.session_repository.revoke_all_for_user(
            user_id,
            reason=reason,
            revoked_at=now,
        )
        await self.token_repository.revoke_refresh_tokens_for_user(
            user_id,
            revoked_at=now,
        )
        await self.token_repository.revoke_password_reset_tokens_for_user(
            user_id,
            revoked_at=now,
        )
        await self.token_repository.revoke_email_change_tokens_for_user(
            user_id,
            revoked_at=now,
        )

    async def _check_password_change_preconditions(
        self,
        *,
        current_password: str,
        new_password: str,
        password_hash: str,
    ) -> None:
        """Perform all expensive password checks without holding row locks."""

        # Core security owns the canonical UTF-8 byte limit. Translate its
        # input-validation failure into the correct public authentication
        # error rather than allowing an oversized current password to become
        # an unexpected HTTP 500 response.
        try:
            current_valid = await asyncio.to_thread(
                verify_password,
                current_password,
                password_hash,
            )
        except ValueError as exc:
            raise InvalidPasswordException() from exc

        if not current_valid:
            raise InvalidPasswordException()

        try:
            new_matches_current = await asyncio.to_thread(
                verify_password,
                new_password,
                password_hash,
            )
        except ValueError as exc:
            raise PasswordPolicyViolationException() from exc

        if new_matches_current:
            raise PasswordPolicyViolationException(
                "The new password must differ from the current account password."
            )

    async def change_password(
        self,
        user_id: uuid.UUID,
        request: PasswordChangeRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> None:
        """Replace the authenticated user's password and revoke old credentials."""

        if not isinstance(user_id, uuid.UUID):
            raise TypeError("user_id must be a UUID instance.")
        if not isinstance(request, PasswordChangeRequest):
            raise TypeError("request must be a PasswordChangeRequest instance.")
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError("client_ip is required for password changes.")

        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.PASSWORD_CHANGE,
            identifiers={"ip": client_ip, "user_id": str(user_id)},
        )

        current_time = self._utc_now(now)
        current_password = request.current_password.get_secret_value()
        new_password = request.new_password.get_secret_value()

        try:
            user = await self.user_repository.get_by_id(user_id)
            if user is None:
                raise UserNotFoundException()
            if not user.is_active:
                raise AccountInactiveException()
            observed_hash = user.password_hash
            # Do not hold a database connection/transaction during Argon2 work.
            await self.session.rollback()

            # Prepare the replacement hash before acquiring the user lock.
            await self._check_password_change_preconditions(
                current_password=current_password,
                new_password=new_password,
                password_hash=observed_hash,
            )
            try:
                new_password_hash = await asyncio.to_thread(
                    hash_password,
                    new_password,
                )
            except ValueError as exc:
                raise PasswordPolicyViolationException() from exc

            for _attempt in range(_MAX_PASSWORD_REVALIDATION_ATTEMPTS):
                locked_user = await self._get_user_for_update(user_id)
                if not locked_user.is_active:
                    raise AccountInactiveException()

                if locked_user.password_hash != observed_hash:
                    # A concurrent password/security operation won the race.
                    # Release the lock before performing another Argon2 check.
                    await self.session.rollback()
                    user = await self.user_repository.get_by_id(user_id)
                    if user is None:
                        raise UserNotFoundException()
                    if not user.is_active:
                        raise AccountInactiveException()
                    observed_hash = user.password_hash
                    await self.session.rollback()
                    await self._check_password_change_preconditions(
                        current_password=current_password,
                        new_password=new_password,
                        password_hash=observed_hash,
                    )
                    continue

                await self.user_repository.update(
                    locked_user,
                    password_hash=new_password_hash,
                )
                await self._revoke_user_credentials(
                    locked_user.id,
                    reason=SessionRevocationReason.PASSWORD_CHANGE,
                    now=current_time,
                )
                await self.session.commit()
                return

            raise InvalidPasswordException()

        except BaseException:
            await self._rollback_safely("password change")
            raise

    async def request_password_reset(
        self,
        request: PasswordResetRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> PasswordResetRequestResponse:
        """Start a non-enumerating reset workflow; deliver only after commit."""

        if not isinstance(request, PasswordResetRequest):
            raise TypeError("request must be a PasswordResetRequest instance.")
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError("client_ip is required for password-reset requests.")

        normalized_email = self._normalize_email(str(request.email))
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.PASSWORD_RESET,
            identifiers={"ip": client_ip, "identity": normalized_email},
        )
        current_time = self._utc_now(now)

        try:
            user = await self.user_repository.get_by_email(normalized_email)
            if user is None:
                await self.session.rollback()
                return PasswordResetRequestResponse()

            # Lock and re-check the identity before issuing a reset token. This
            # prevents a concurrent email change from causing a reset link to
            # be delivered to a stale address.
            locked_user = await self.user_repository.get_by_id_for_update(user.id)
            if (
                locked_user is None
                or not locked_user.is_active
                or locked_user.email != normalized_email
            ):
                await self.session.rollback()
                return PasswordResetRequestResponse()

            recipient = locked_user.email
            raw_token = generate_secure_token()
            expires_at = current_time + timedelta(
                minutes=settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES
            )
            reset_token: PasswordResetToken | None = (
                await self.token_repository.create_password_reset_token(
                    user.id,
                    token_hash=hash_token(raw_token),
                    expires_at=expires_at,
                    created_at=current_time,
                )
            )
            if reset_token is None:
                await self.session.rollback()
                return PasswordResetRequestResponse()

            # Persist the token digest before any provider network operation.
            await self.session.commit()

        except BaseException:
            await self._rollback_safely("password-reset token creation")
            raise

        try:
            await self.email_sender.send_password_reset_email(
                recipient=recipient,
                token=raw_token,
            )
        except Exception as exc:
            # Never log provider exception text or payloads: they may contain
            # recipient data or the raw one-time token.
            logger.error(
                "Password-reset email delivery failed (exception_type=%s).",
                type(exc).__name__,
            )
            return PasswordResetRequestResponse()

        try:
            marked = await self.token_repository.mark_password_reset_email_sent(
                reset_token,
                sent_at=self._utc_now(),
            )
            if marked:
                await self.session.commit()
            else:
                await self.session.rollback()
                logger.warning(
                    "Password-reset email was delivered, but its token was no longer active."
                )
        except Exception as exc:
            await self._rollback_safely(
                "password-reset delivery timestamp update"
            )
            logger.error(
                "Password-reset delivery timestamp update failed (exception_type=%s).",
                type(exc).__name__,
            )

        return PasswordResetRequestResponse()

    async def confirm_password_reset(
        self,
        request: PasswordResetConfirmRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> None:
        """Consume a reset token once, replace the password and revoke sessions."""

        if not isinstance(request, PasswordResetConfirmRequest):
            raise TypeError(
                "request must be a PasswordResetConfirmRequest instance."
            )
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError(
                "client_ip is required for password-reset confirmation."
            )

        raw_token = request.token.get_secret_value()
        token_hash_value = hash_token(raw_token)
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.PASSWORD_RESET_CONFIRM,
            identifiers={"ip": client_ip, "identity": token_hash_value},
        )
        current_time = self._utc_now(now)
        new_password = request.new_password.get_secret_value()

        try:
            # Unlocked preflight: resolve the target account and validate token
            # state, but do not hold a lock while Argon2 verifies/hashes.
            preflight_token = (
                await self.token_repository.get_password_reset_token_by_hash(
                    token_hash_value
                )
            )
            if preflight_token is None:
                raise InvalidPasswordResetTokenException()
            if preflight_token.used_at is not None:
                raise UsedPasswordResetTokenException()
            if preflight_token.revoked_at is not None:
                raise InvalidPasswordResetTokenException()
            if preflight_token.expires_at <= current_time:
                raise ExpiredPasswordResetTokenException()

            target_user_id = preflight_token.user_id
            preflight_user = await self.user_repository.get_by_id(target_user_id)
            if preflight_user is None:
                raise InvalidPasswordResetTokenException()
            if not preflight_user.is_active:
                raise AccountInactiveException()
            observed_password_hash = preflight_user.password_hash

            # Release the read transaction/connection before CPU-heavy work.
            await self.session.rollback()
            try:
                new_password_matches_current = await asyncio.to_thread(
                    verify_password,
                    new_password,
                    observed_password_hash,
                )
            except ValueError as exc:
                raise PasswordPolicyViolationException() from exc

            if new_password_matches_current:
                raise PasswordPolicyViolationException(
                    "The new password must differ from the current account password."
                )
            try:
                new_password_hash = await asyncio.to_thread(
                    hash_password,
                    new_password,
                )
            except ValueError as exc:
                raise PasswordPolicyViolationException() from exc

            # Repository method locks user first and token second. Re-read the
            # account under that lock and fail closed if its password changed
            # since preflight. A legitimate concurrent password change revokes
            # reset tokens in the same transaction, so a still-active token
            # with a changed password hash is an inconsistent security state.
            reset_token = (
                await self.token_repository.get_password_reset_token_by_hash_for_update(
                    token_hash_value
                )
            )
            if reset_token is None or reset_token.user_id != target_user_id:
                raise InvalidPasswordResetTokenException()
            if reset_token.used_at is not None:
                raise UsedPasswordResetTokenException()
            if reset_token.revoked_at is not None:
                raise InvalidPasswordResetTokenException()
            if reset_token.expires_at <= current_time:
                raise ExpiredPasswordResetTokenException()

            user = await self._get_user_for_update(target_user_id)
            if not user.is_active:
                raise AccountInactiveException()
            if user.password_hash != observed_password_hash:
                raise InvalidPasswordResetTokenException()

            consumed = await self.token_repository.mark_password_reset_token_used(
                reset_token,
                used_at=current_time,
            )
            if not consumed:
                raise InvalidPasswordResetTokenException()

            await self.user_repository.update(
                user,
                password_hash=new_password_hash,
            )
            await self._revoke_user_credentials(
                user.id,
                reason=SessionRevocationReason.PASSWORD_RESET,
                now=current_time,
            )
            await self.session.commit()

        except BaseException:
            await self._rollback_safely("password reset confirmation")
            raise

    async def _rollback_safely(self, operation: str) -> None:
        """Rollback without masking the original service failure."""

        try:
            await self.session.rollback()
        except BaseException as rollback_error:
            # Avoid logging the database exception text or traceback here:
            # driver exceptions can include SQL and bound parameter details.
            logger.error(
                "Database rollback failed during %s (exception_type=%s).",
                operation,
                type(rollback_error).__name__,
            )
