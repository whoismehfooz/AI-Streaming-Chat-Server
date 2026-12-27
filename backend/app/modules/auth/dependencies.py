"""FastAPI dependency composition for authentication workflows.

Authentication resolves a valid access JWT to a live persisted session and
active user. Email verification remains a separate authorization requirement:
only routes that explicitly depend on ``CurrentVerifiedUser`` require it.

Service factories share FastAPI's request-scoped AsyncSession dependency and
PostgreSQL-backed rate limiter. The email sender is provider-neutral. When
Resend is not configured in development/testing, a safe unavailable adapter
is supplied so account creation and non-enumerating recovery responses can
still work while delivery reports failure. Production settings require the
Resend API key at startup.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.dependencies import get_db_session
from app.exceptions.authentication import (
    AuthenticationRequiredException,
    EmailVerificationRequiredException,
)
from app.integrations.email.base import AuthEmailSender, EmailProviderError
from app.integrations.email.resend_client import ResendEmailClient
from app.modules.auth.models.session import AuthSession
from app.modules.auth.services.auth_service import AuthService
from app.modules.auth.services.email_verification_service import EmailVerificationService
from app.modules.auth.services.password_service import PasswordService
from app.modules.auth.services.rate_limit_service import AuthenticationRateLimiter
from app.modules.auth.services.session_service import SessionService
from app.modules.auth.services.token_service import AccessTokenClaims, TokenService
from app.modules.users.models.user import User


bearer_access_token_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAccessToken",
    bearerFormat="JWT",
    description="Short-lived JWT access token issued by the authentication service.",
)


class _UnavailableAuthEmailSender:
    """Safe development fallback when transactional email is not configured."""

    @staticmethod
    def _unavailable(operation: str) -> EmailProviderError:
        return EmailProviderError(
            operation=operation,
            provider_code="not_configured",
            retryable=False,
        )

    async def send_verification_email(self, *, recipient: str, token: str) -> None:
        raise self._unavailable("send_verification_email")

    async def send_password_reset_email(self, *, recipient: str, token: str) -> None:
        raise self._unavailable("send_password_reset_email")

    async def send_email_change_verification_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        raise self._unavailable("send_email_change_verification_email")


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Identity resolved from a valid access JWT and a live DB session."""

    user: User
    session: AuthSession
    claims: AccessTokenClaims

    @property
    def user_id(self) -> uuid.UUID:
        return self.user.id


async def get_authentication_rate_limiter() -> AuthenticationRateLimiter:
    """Provide a stateless limiter whose quota state lives in PostgreSQL."""

    return AuthenticationRateLimiter()


async def get_auth_email_sender() -> AuthEmailSender:
    """Provide the configured Resend adapter or a safe unavailable adapter."""

    if settings.RESEND_API_KEY is None:
        return cast(AuthEmailSender, _UnavailableAuthEmailSender())
    return ResendEmailClient(settings)


async def get_token_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    rate_limiter: Annotated[
        AuthenticationRateLimiter,
        Depends(get_authentication_rate_limiter),
    ],
) -> TokenService:
    return TokenService(session, rate_limiter=rate_limiter)


async def get_email_verification_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    email_sender: Annotated[AuthEmailSender, Depends(get_auth_email_sender)],
    rate_limiter: Annotated[
        AuthenticationRateLimiter,
        Depends(get_authentication_rate_limiter),
    ],
) -> EmailVerificationService:
    return EmailVerificationService(
        session,
        email_sender=email_sender,
        rate_limiter=rate_limiter,
    )


async def get_auth_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    email_verification_service: Annotated[
        EmailVerificationService,
        Depends(get_email_verification_service),
    ],
    rate_limiter: Annotated[
        AuthenticationRateLimiter,
        Depends(get_authentication_rate_limiter),
    ],
) -> AuthService:
    return AuthService(
        session,
        email_verification_workflow=email_verification_service,
        rate_limiter=rate_limiter,
    )


async def get_password_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    email_sender: Annotated[AuthEmailSender, Depends(get_auth_email_sender)],
    rate_limiter: Annotated[
        AuthenticationRateLimiter,
        Depends(get_authentication_rate_limiter),
    ],
) -> PasswordService:
    return PasswordService(
        session,
        email_sender=email_sender,
        rate_limiter=rate_limiter,
    )


async def get_session_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> SessionService:
    return SessionService(session)


async def get_current_principal(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_access_token_scheme),
    ],
    token_service: Annotated[TokenService, Depends(get_token_service)],
) -> AuthenticatedPrincipal:
    """Authenticate bearer credentials and resolve their persisted identity."""

    if credentials is None:
        raise AuthenticationRequiredException()
    if credentials.scheme.casefold() != "bearer" or not credentials.credentials:
        raise AuthenticationRequiredException()

    user, auth_session, claims = await token_service.authenticate_access_token(
        credentials.credentials
    )
    return AuthenticatedPrincipal(
        user=user,
        session=auth_session,
        claims=claims,
    )


async def get_current_user(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> User:
    return principal.user


async def get_current_session(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> AuthSession:
    return principal.session


async def get_current_user_id(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> uuid.UUID:
    return principal.user_id


async def get_current_access_token_claims(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> AccessTokenClaims:
    return principal.claims


async def get_verified_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    if current_user.is_verified is not True:
        raise EmailVerificationRequiredException()
    return current_user


CurrentPrincipal = Annotated[AuthenticatedPrincipal, Depends(get_current_principal)]
CurrentUser = Annotated[User, Depends(get_current_user)]
CurrentVerifiedUser = Annotated[User, Depends(get_verified_user)]
CurrentAuthSession = Annotated[AuthSession, Depends(get_current_session)]
CurrentUserId = Annotated[uuid.UUID, Depends(get_current_user_id)]
CurrentAccessTokenClaims = Annotated[
    AccessTokenClaims,
    Depends(get_current_access_token_claims),
]


__all__ = [
    "AuthenticatedPrincipal",
    "CurrentAccessTokenClaims",
    "CurrentAuthSession",
    "CurrentPrincipal",
    "CurrentUser",
    "CurrentUserId",
    "CurrentVerifiedUser",
    "bearer_access_token_scheme",
    "get_auth_email_sender",
    "get_auth_service",
    "get_authentication_rate_limiter",
    "get_current_access_token_claims",
    "get_current_principal",
    "get_current_session",
    "get_current_user",
    "get_current_user_id",
    "get_email_verification_service",
    "get_password_service",
    "get_session_service",
    "get_token_service",
    "get_verified_user",
]
