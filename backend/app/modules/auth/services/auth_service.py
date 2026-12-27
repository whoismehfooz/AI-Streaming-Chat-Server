"""Registration and password-login application workflows.

This service coordinates user creation, email verification, persistent
sessions, access-token issuance and authentication abuse controls. It contains
no HTTP or provider-SDK concerns.

Transaction ownership
---------------------
* ``UserService`` owns and commits registration's user-creation transaction.
* ``EmailVerificationService`` owns its verification-token transaction and
  commits the token before attempting provider delivery.
* ``AuthService`` owns login's transaction: optional password-hash upgrade,
  session creation and initial refresh-token persistence are committed
  atomically.
* ``TokenService.issue_token_pair`` flushes but never commits.

Password hashing and verification use ``asyncio.to_thread``. Argon2 is
intentionally CPU-expensive; running it directly on the event loop would
block unrelated requests. The user row is locked only after password
verification. If the password hash changed between the initial read and lock,
the transaction is rolled back and verification is retried against the fresh
hash without holding a row lock during Argon2 work.

The ``client_ip`` argument must come from the socket peer or a correctly
configured trusted-proxy chain. Never trust arbitrary client-supplied
``X-Forwarded-For`` values.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import hash_password, verify_password_and_update
from app.exceptions.authentication import (
    AccountInactiveException,
    EmailVerificationRequiredException,
    InvalidCredentialsException,
)
from app.modules.auth.models.session import AuthSession
from app.modules.auth.repositories.session_repository import SessionRepository
from app.modules.auth.schemas.login import LoginRequest, LoginResponse
from app.modules.auth.schemas.registration import (
    RegistrationRequest,
    RegistrationResponse,
)
from app.modules.auth.services.rate_limit_service import (
    AuthenticationRateLimiter,
    AuthenticationRateLimitOperation,
)
from app.modules.auth.services.token_service import TokenService
from app.modules.users.models.user import User
from app.modules.users.repositories.user_repository import UserRepository
from app.modules.users.schemas.user import UserResponse
from app.modules.users.services.user_service import UserService


logger = logging.getLogger(__name__)
_MAX_LOGIN_REVALIDATION_ATTEMPTS = 3


class EmailVerificationWorkflow(Protocol):
    """Provider-neutral contract required to start registration verification."""

    async def start_for_user(self, user: User) -> bool:
        """Persist a verification token and attempt delivery after commit."""
        ...


class AuthService:
    """Create accounts and authenticate users with email/password credentials."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        email_verification_workflow: EmailVerificationWorkflow,
        rate_limiter: AuthenticationRateLimiter | None = None,
    ) -> None:
        if session is None:
            raise ValueError("session is required.")
        if email_verification_workflow is None:
            raise ValueError("email_verification_workflow is required.")

        self.session = session
        self.user_service = UserService(session)
        self.user_repository = UserRepository(session)
        self.session_repository = SessionRepository(session)
        self.rate_limiter = rate_limiter or AuthenticationRateLimiter()
        self.token_service = TokenService(session, rate_limiter=self.rate_limiter)
        self.email_verification_workflow = email_verification_workflow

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
    async def _perform_dummy_password_work(password: str) -> None:
        """Make unknown-account login attempts pay a comparable Argon2 cost."""

        try:
            await asyncio.to_thread(hash_password, password)
        except (TypeError, ValueError):
            # Request schemas enforce the primitive's input bounds. Retain a
            # safe direct-service behavior for malformed internal callers.
            return

    async def _get_user_for_update(self, user_id: uuid.UUID) -> User | None:
        """Lock and refresh a user row using the current repository contract.

        UserRepository owns the locking read so all account-security workflows
        share one consistent query and identity-map refresh behavior.
        """

        return await self.user_repository.get_by_id_for_update(user_id)

    async def register(
        self,
        request: RegistrationRequest,
        *,
        client_ip: str,
    ) -> RegistrationResponse:
        """Create a user and start email verification after user commit."""

        if not isinstance(request, RegistrationRequest):
            raise TypeError("request must be a RegistrationRequest instance.")
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError("client_ip is required for registration.")

        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.REGISTRATION,
            identifiers={"ip": client_ip},
        )

        password_hash = await asyncio.to_thread(
            hash_password,
            request.password.get_secret_value(),
        )
        user = await self.user_service.create_user(
            email=self._normalize_email(str(request.email)),
            password_hash=password_hash,
            commit=True,
        )

        # UserService has committed the account. The verification service owns
        # its separate token transaction and provider call.
        user_response = UserResponse.model_validate(user)
        email_sent = await self.email_verification_workflow.start_for_user(user)
        return RegistrationResponse(
            user=user_response,
            verification_email_sent=email_sent,
        )

    async def login(
        self,
        request: LoginRequest,
        *,
        client_ip: str,
        user_agent: str | None = None,
        device_label: str | None = None,
        now: datetime | None = None,
    ) -> LoginResponse:
        """Verify credentials and atomically create a persistent session."""

        if not isinstance(request, LoginRequest):
            raise TypeError("request must be a LoginRequest instance.")
        if not isinstance(client_ip, str) or not client_ip.strip():
            raise ValueError("client_ip is required for login.")

        email = self._normalize_email(str(request.email))
        password = request.password.get_secret_value()
        await self.rate_limiter.enforce(
            AuthenticationRateLimitOperation.LOGIN,
            identifiers={"ip": client_ip, "identity": email},
        )

        current_time = self._utc_now(now)

        try:
            user = await self.user_repository.get_by_email(email)
            if user is None:
                await self.session.rollback()
                await self._perform_dummy_password_work(password)
                raise InvalidCredentialsException()

            user_id = user.id
            observed_hash = user.password_hash
            # Release the read transaction/connection before Argon2 work.
            await self.session.rollback()

            # Never hold a database row lock during deliberately expensive
            # password verification. Retry a bounded number of times if a
            # concurrent password/security operation changes the stored hash.
            for _attempt in range(_MAX_LOGIN_REVALIDATION_ATTEMPTS):
                try:
                    password_valid, replacement_hash = await asyncio.to_thread(
                        verify_password_and_update,
                        password,
                        observed_hash,
                    )
                except (TypeError, ValueError):
                    password_valid, replacement_hash = False, None

                if not password_valid:
                    raise InvalidCredentialsException()

                locked_user = await self._get_user_for_update(user_id)
                if locked_user is None or locked_user.email != email:
                    raise InvalidCredentialsException()

                if locked_user.password_hash != observed_hash:
                    # Release the lock and read transaction before the next
                    # Argon2 verification. The account identifier is immutable.
                    await self.session.rollback()
                    user = await self.user_repository.get_by_email(email)
                    if user is None:
                        await self.session.rollback()
                        await self._perform_dummy_password_work(password)
                        raise InvalidCredentialsException()
                    observed_hash = user.password_hash
                    await self.session.rollback()
                    continue

                user = locked_user
                break
            else:
                raise InvalidCredentialsException()

            if not user.is_active:
                raise AccountInactiveException()
            if not user.is_verified:
                raise EmailVerificationRequiredException()

            if replacement_hash is not None:
                await self.user_repository.update(
                    user,
                    password_hash=replacement_hash,
                )

            session_expires_at = current_time + timedelta(
                days=settings.REFRESH_TOKEN_EXPIRE_DAYS
            )
            auth_session: AuthSession = await self.session_repository.create(
                user.id,
                expires_at=session_expires_at,
                client_ip=client_ip,
                user_agent=user_agent,
                device_label=device_label,
                last_used_at=current_time,
            )
            token_pair = await self.token_service.issue_token_pair(
                user_id=user.id,
                session_id=auth_session.id,
                now=current_time,
            )

            # Materialize response data before commit so this service does not
            # depend on ORM attribute access after transaction completion.
            user_response = UserResponse.model_validate(user)
            response = LoginResponse(user=user_response, tokens=token_pair)

            # Hash upgrade, session and initial refresh token commit together.
            await self.session.commit()
            return response

        except BaseException:
            await self._rollback_safely("login")
            raise

    async def _rollback_safely(self, operation: str) -> None:
        """Rollback without masking the original operation failure."""

        try:
            await self.session.rollback()
        except BaseException:
            logger.exception("Database rollback failed during %s.", operation)
