"""Registration email verification and verified email-address changes.

Security and transaction boundaries
-----------------------------------
* Opaque verification tokens are generated with a cryptographically secure
  random generator. Only SHA-256 token digests are persisted.
* Registration and email-change tokens are separated by ``pending_email`` and
  are retrieved through repository methods that enforce that distinction.
* User and token rows are locked in the repository's established order:
  user first, then the relevant token row.
* Token creation is committed before an email-provider network request. No
  database transaction or row lock is held while awaiting email delivery.
* Verification consumes the token and mutates account state in one database
  transaction. A token can be consumed only once.
* Email-change completion revokes existing sessions, refresh credentials and
  outstanding password-reset credentials because the account's login identity
  has changed. The user must authenticate again after the change.
* Public resend responses do not disclose whether an account exists, is
  inactive, or is already verified.

The email sender is injected through a provider-neutral protocol. Provider
configuration, retries and transport-specific behavior belong to the email
integration layer, not this application service.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.enums import SessionRevocationReason
from app.core.security import generate_secure_token, hash_token, verify_password
from app.exceptions.authentication import (
    AccountInactiveException,
    EmailAlreadyVerifiedException,
    EmailVerificationRequiredException,
    ExpiredEmailVerificationTokenException,
    InvalidEmailVerificationTokenException,
    InvalidPasswordException,
    UsedEmailVerificationTokenException,
)
from app.exceptions.base import EmailAlreadyRegisteredException
from app.exceptions.resources import UserNotFoundException
from app.modules.auth.models.email_verification_token import EmailVerificationToken
from app.modules.auth.repositories.session_repository import SessionRepository
from app.modules.auth.repositories.token_repository import TokenRepository
from app.modules.auth.schemas.verification import (
    EmailChangeRequest,
    EmailChangeRequestResponse,
    EmailChangeVerificationRequest,
    EmailVerificationRequest,
    EmailVerificationResponse,
    ResendVerificationRequest,
    ResendVerificationResponse,
)
from app.modules.auth.services.rate_limit_service import (
    AuthenticationRateLimiter,
    AuthenticationRateLimitOperation,
)
from app.modules.users.models.user import User
from app.modules.users.repositories.user_repository import UserRepository


logger = logging.getLogger(__name__)


class VerificationEmailSender(Protocol):
    """Provider-neutral operations required by verification workflows."""

    async def send_verification_email(self, *, recipient: str, token: str) -> None:
        """Deliver an initial account-verification message."""
        ...

    async def send_email_change_verification_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        """Deliver proof-of-ownership instructions to a pending address."""
        ...


class EmailVerificationService:
    """Issue, deliver and consume registration and email-change credentials."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        email_sender: VerificationEmailSender,
        rate_limiter: AuthenticationRateLimiter | None = None,
    ) -> None:
        if session is None:
            raise ValueError("session is required.")
        if email_sender is None:
            raise ValueError("email_sender is required.")

        self.session = session
        self.token_repository = TokenRepository(session)
        self.user_repository = UserRepository(session)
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

    @staticmethod
    def _validate_client_ip(client_ip: str) -> str:
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError("client_ip is required for this operation.")
        return client_ip

    async def _rollback_safely(self, operation: str) -> None:
        """Rollback without replacing the exception that caused the rollback."""

        try:
            await self.session.rollback()
        except Exception:
            logger.exception("Database rollback failed during %s.", operation)

    async def _deliver_and_mark_sent(
        self,
        token_record: EmailVerificationToken,
        *,
        recipient: str,
        raw_token: str,
        email_change: bool,
    ) -> bool:
        """Deliver after commit, then persist provider success when possible."""

        try:
            if email_change:
                await self.email_sender.send_email_change_verification_email(
                    recipient=recipient,
                    token=raw_token,
                )
            else:
                await self.email_sender.send_verification_email(
                    recipient=recipient,
                    token=raw_token,
                )
        except Exception as exc:
            # Cancellation is a BaseException on supported Python versions and
            # deliberately propagates. The already-committed token remains
            # valid so the user can request another message later.
            logger.error(
                "Verification email delivery failed (exception_type=%s).",
                type(exc).__name__,
            )
            return False

        try:
            marked = await self.token_repository.mark_email_verification_email_sent(
                token_record,
                sent_at=self._utc_now(),
            )
            if marked:
                await self.session.commit()
            else:
                await self.session.rollback()
                logger.warning(
                    "Verification email was delivered but its token was no longer active."
                )
        except Exception as exc:
            await self._rollback_safely("verification email sent timestamp update")
            # Delivery already succeeded. A bookkeeping failure must not be
            # misreported as a provider-delivery failure.
            logger.error(
                "Verification email sent timestamp update failed (exception_type=%s).",
                type(exc).__name__,
            )

        return True

    async def _issue_registration_token(self, user: User, *, now: datetime) -> bool:
        """Create and commit a fresh registration token for a locked user."""

        if not user.is_active or user.is_verified:
            await self.session.rollback()
            return False

        raw_token = generate_secure_token()
        try:
            record = await self.token_repository.create_email_verification_token(
                user.id,
                token_hash=hash_token(raw_token),
                expires_at=now + timedelta(
                    minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES
                ),
                created_at=now,
            )
            if record is None:
                await self.session.rollback()
                return False
            await self.session.commit()
        except BaseException:
            await self._rollback_safely("registration verification token creation")
            raise

        return await self._deliver_and_mark_sent(
            record,
            recipient=user.email,
            raw_token=raw_token,
            email_change=False,
        )

    async def start_for_user(self, user: User, *, now: datetime | None = None) -> bool:
        """Start the registration verification workflow for AuthService.

        Registration rate limiting is already enforced by AuthService before
        account creation. This internal workflow intentionally does not charge
        the same request against a second verification quota.
        """

        if not isinstance(user, User):
            raise TypeError("user must be a User instance.")
        if not isinstance(user.id, uuid.UUID):
            raise ValueError("user must have a persisted UUID before verification.")

        current_time = self._utc_now(now)
        try:
            locked_user = await self.user_repository.get_by_id_for_update(user.id)
            if locked_user is None:
                await self.session.rollback()
                return False
            return await self._issue_registration_token(
                locked_user,
                now=current_time,
            )
        except BaseException:
            await self._rollback_safely("starting registration verification")
            raise

    async def resend_verification_email(
        self,
        request: ResendVerificationRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> ResendVerificationResponse:
        """Resend verification without revealing account existence or state."""

        if not isinstance(request, ResendVerificationRequest):
            raise TypeError("request must be a ResendVerificationRequest instance.")
        source_ip = self._validate_client_ip(client_ip)
        normalized_email = self._normalize_email(str(request.email))
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.EMAIL_VERIFICATION,
            identifiers={"ip": source_ip, "identity": normalized_email},
        )

        current_time = self._utc_now(now)
        try:
            user = await self.user_repository.get_by_email_for_update(normalized_email)
            if user is None or not user.is_active or user.is_verified:
                await self.session.rollback()
                return ResendVerificationResponse()

            await self._issue_registration_token(user, now=current_time)
            # The schema response is intentionally identical for unknown,
            # inactive, already-verified and eligible accounts.
            return ResendVerificationResponse()
        except BaseException:
            await self._rollback_safely("resending registration verification")
            raise

    async def verify_email(
        self,
        request: EmailVerificationRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> EmailVerificationResponse:
        """Consume a registration-only token and mark its account verified."""

        if not isinstance(request, EmailVerificationRequest):
            raise TypeError("request must be an EmailVerificationRequest instance.")
        source_ip = self._validate_client_ip(client_ip)
        token_digest = hash_token(request.token.get_secret_value())
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.EMAIL_VERIFICATION,
            identifiers={"ip": source_ip, "identity": token_digest},
        )

        current_time = self._utc_now(now)
        try:
            record = await self.token_repository.get_registration_verification_token_by_hash_for_update(
                token_digest
            )
            if record is None:
                raise InvalidEmailVerificationTokenException()

            self._validate_token_state(record, current_time)
            user = await self.user_repository.get_by_id(record.user_id)
            if user is None:
                raise InvalidEmailVerificationTokenException()
            if not user.is_active:
                raise AccountInactiveException()

            if user.is_verified:
                if not await self.token_repository.mark_email_verification_token_used(
                    record,
                    used_at=current_time,
                ):
                    raise InvalidEmailVerificationTokenException()
                await self.session.commit()
                raise EmailAlreadyVerifiedException()

            user.is_verified = True
            if not await self.token_repository.mark_email_verification_token_used(
                record,
                used_at=current_time,
            ):
                raise InvalidEmailVerificationTokenException()

            await self.session.flush()
            await self.session.commit()
            return EmailVerificationResponse()
        except EmailAlreadyVerifiedException:
            raise
        except BaseException:
            await self._rollback_safely("registration email verification")
            raise

    @classmethod
    def _validate_token_state(
        cls,
        record: EmailVerificationToken,
        now: datetime,
    ) -> None:
        if record.used_at is not None:
            raise UsedEmailVerificationTokenException()
        if record.revoked_at is not None:
            raise InvalidEmailVerificationTokenException()
        expires_at = cls._utc_now(record.expires_at)
        if expires_at <= now:
            raise ExpiredEmailVerificationTokenException()

    async def request_email_change(
        self,
        user_id: uuid.UUID,
        request: EmailChangeRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> EmailChangeRequestResponse:
        """Reauthenticate, bind a pending address to a token and deliver it."""

        if not isinstance(user_id, uuid.UUID):
            raise TypeError("user_id must be a UUID instance.")
        if not isinstance(request, EmailChangeRequest):
            raise TypeError("request must be an EmailChangeRequest instance.")

        source_ip = self._validate_client_ip(client_ip)
        pending_email = self._normalize_email(str(request.new_email))
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.EMAIL_CHANGE,
            identifiers={"ip": source_ip, "identity": str(user_id)},
        )

        current_time = self._utc_now(now)
        current_password = request.current_password.get_secret_value()

        try:
            # Argon2 is intentionally performed before acquiring the account
            # row lock. It is CPU-expensive, so doing it while holding a lock
            # would increase contention across concurrent account operations.
            observed_user = await self.user_repository.get_by_id(user_id)
            if observed_user is None:
                raise UserNotFoundException()
            if not observed_user.is_active:
                raise AccountInactiveException()
            if not observed_user.is_verified:
                raise EmailVerificationRequiredException()

            observed_password_hash = observed_user.password_hash
            try:
                password_matches = await asyncio.to_thread(
                    verify_password,
                    current_password,
                    observed_password_hash,
                )
            except (TypeError, ValueError):
                password_matches = False
            if not password_matches:
                raise InvalidPasswordException()

            # Re-read under lock and verify that the credential did not change
            # during Argon2 verification. This serializes the change against
            # password reset/change and account deactivation.
            user = await self.user_repository.get_by_id_for_update(user_id)
            if user is None:
                raise UserNotFoundException()
            if not user.is_active:
                raise AccountInactiveException()
            if not user.is_verified:
                raise EmailVerificationRequiredException()
            if user.password_hash != observed_password_hash:
                raise InvalidPasswordException()

            if pending_email == user.email:
                raise EmailAlreadyRegisteredException()

            existing = await self.user_repository.get_by_email(pending_email)
            if existing is not None and existing.id != user.id:
                raise EmailAlreadyRegisteredException()

            raw_token = generate_secure_token()
            record = await self.token_repository.create_email_verification_token(
                user.id,
                token_hash=hash_token(raw_token),
                pending_email=pending_email,
                expires_at=current_time + timedelta(
                    minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES
                ),
                created_at=current_time,
            )
            if record is None:
                raise UserNotFoundException()
            await self.session.commit()
        except BaseException:
            await self._rollback_safely("email-change request")
            raise

        delivered = await self._deliver_and_mark_sent(
            record,
            recipient=pending_email,
            raw_token=raw_token,
            email_change=True,
        )
        return EmailChangeRequestResponse(accepted=True, delivered=delivered)

    @staticmethod
    def _is_user_email_unique_violation(exc: IntegrityError) -> bool:
        """Identify the users.email uniqueness constraint across PG drivers."""

        original = exc.orig
        diagnostic = getattr(original, "diag", None)
        constraint_name = (
            getattr(diagnostic, "constraint_name", None)
            or getattr(original, "constraint_name", None)
        )
        return constraint_name == "uq_users_email"

    async def verify_email_change(
        self,
        request: EmailChangeVerificationRequest,
        *,
        client_ip: str,
        now: datetime | None = None,
    ) -> EmailVerificationResponse:
        """Atomically change the address and revoke credentials tied to the old identity."""

        if not isinstance(request, EmailChangeVerificationRequest):
            raise TypeError("request must be an EmailChangeVerificationRequest instance.")
        source_ip = self._validate_client_ip(client_ip)
        token_digest = hash_token(request.token.get_secret_value())
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.EMAIL_CHANGE,
            identifiers={"ip": source_ip, "identity": token_digest},
        )

        current_time = self._utc_now(now)
        try:
            record = await self.token_repository.get_email_change_token_by_hash_for_update(
                token_digest
            )
            if record is None or record.pending_email is None:
                raise InvalidEmailVerificationTokenException()

            self._validate_token_state(record, current_time)
            user = await self.user_repository.get_by_id(record.user_id)
            if user is None:
                raise InvalidEmailVerificationTokenException()
            if not user.is_active:
                raise AccountInactiveException()
            if not user.is_verified:
                raise EmailVerificationRequiredException()

            pending_email = self._normalize_email(record.pending_email)
            existing = await self.user_repository.get_by_email(pending_email)
            if existing is not None and existing.id != user.id:
                raise EmailAlreadyRegisteredException()

            # Consume first within the same transaction. If the uniqueness
            # constraint or any later operation fails, rollback restores the
            # token to its previous unconsumed state.
            consumed = await self.token_repository.mark_email_verification_token_used(
                record,
                used_at=current_time,
            )
            if not consumed:
                raise InvalidEmailVerificationTokenException()

            user.email = pending_email
            await self.session.flush()

            # A verified email address is a primary login/recovery identity.
            # Revoke all sessions and refresh/reset credentials so the old
            # identity cannot continue to exercise existing authentication.
            await self.session_repository.revoke_all_for_user(
                user.id,
                reason=SessionRevocationReason.SECURITY_EVENT,
                revoked_at=current_time,
            )
            await self.token_repository.revoke_refresh_tokens_for_user(
                user.id,
                revoked_at=current_time,
            )
            await self.token_repository.revoke_password_reset_tokens_for_user(
                user.id,
                revoked_at=current_time,
            )
            await self.token_repository.revoke_email_change_tokens_for_user(
                user.id,
                revoked_at=current_time,
            )

            await self.session.commit()
            return EmailVerificationResponse(
                message="Email address changed and verified successfully. Please sign in again."
            )
        except IntegrityError as exc:
            await self._rollback_safely("email-change verification integrity failure")
            if self._is_user_email_unique_violation(exc):
                raise EmailAlreadyRegisteredException() from exc
            raise
        except BaseException:
            await self._rollback_safely("email-change verification")
            raise


__all__ = ["EmailVerificationService", "VerificationEmailSender"]
