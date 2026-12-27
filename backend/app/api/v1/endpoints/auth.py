"""Authentication and authenticated-session HTTP endpoints.

This router is intentionally limited to authentication concerns:

* account registration and credential login;
* access/refresh-token rotation;
* current-session and account-wide logout;
* authenticated-session listing and revocation;
* authenticated password changes;
* public password-reset initiation and confirmation.

Email verification and email-address-change routes belong to ``email.py``.
User profile/self-service routes belong to ``user.py``.

Business rules remain in the existing Auth services. This module only
validates HTTP input through the existing Pydantic schemas, supplies trusted
request metadata and authenticated identity, invokes the services, and
selects HTTP response contracts.

Client IP addresses are obtained from the ASGI socket peer by the existing
``get_client_ip`` helper. Forwarding headers are deliberately not trusted by
this router. If the application runs behind a reverse proxy, proxy-header
handling must be configured at the ASGI server boundary with an explicit
trusted-proxy allowlist.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response, status

from app.api.dependencies import (
    AuthServiceDep,
    PasswordServiceDep,
    SessionServiceDep,
    TokenServiceDep,
)
from app.modules.auth.dependencies import CurrentPrincipal
from app.modules.auth.schemas.login import LoginRequest, LoginResponse
from app.modules.auth.schemas.password import (
    PasswordChangeRequest,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    PasswordResetRequestResponse,
)
from app.modules.auth.schemas.registration import (
    RegistrationRequest,
    RegistrationResponse,
)
from app.modules.auth.schemas.session import (
    GlobalSessionRevocationResponse,
    SessionListResponse,
    SessionRevocationResponse,
)
from app.modules.auth.schemas.tokens import RefreshTokenRequest, TokenPairResponse
from app.modules.auth.services.rate_limit_service import get_client_ip


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)

_MAX_USER_AGENT_LENGTH = 1024
_MAX_SESSION_PAGE_SIZE = 100


# ---------------------------------------------------------------------------
# Request metadata
# ---------------------------------------------------------------------------


def _get_user_agent(request: Request) -> str | None:
    """Return bounded, optional client metadata for session auditing.

    User-Agent is untrusted descriptive metadata, never an identity or
    authorization input. Truncation keeps it within the persisted session
    column's existing 1,024-character contract.
    """

    value = request.headers.get("user-agent")
    if value is None:
        return None

    normalized = value.strip()
    if not normalized:
        return None

    return normalized[:_MAX_USER_AGENT_LENGTH]


# ---------------------------------------------------------------------------
# Registration and login
# ---------------------------------------------------------------------------


@router.post(
    "/register",
    response_model=RegistrationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register an account",
    description=(
        "Create an account using the existing AuthService. The service hashes "
        "the password, persists the user, and starts the initial email "
        "verification workflow. Verification and resend endpoints are exposed "
        "separately by the email router."
    ),
    responses={
        status.HTTP_409_CONFLICT: {
            "description": "An account already exists for the supplied email address."
        },
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "The registration payload is invalid."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The registration rate limit has been exceeded."
        },
    },
)
async def register(
    payload: RegistrationRequest,
    request: Request,
    auth_service: AuthServiceDep,
) -> RegistrationResponse:
    """Create a user and initiate the persisted verification-email workflow."""

    return await auth_service.register(
        payload,
        client_ip=get_client_ip(request),
    )


@router.post(
    "/login",
    response_model=LoginResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate with email and password",
    description=(
        "Verify credentials and create a persisted authenticated session. "
        "The response contains a short-lived access JWT and a one-time "
        "refresh credential. Unverified or inactive accounts are not issued "
        "tokens."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "The supplied credentials are invalid."
        },
        status.HTTP_403_FORBIDDEN: {
            "description": "The account is inactive or requires email verification."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The login rate limit has been exceeded."
        },
    },
)
async def login(
    payload: LoginRequest,
    request: Request,
    auth_service: AuthServiceDep,
) -> LoginResponse:
    """Authenticate credentials and issue a persisted token pair."""

    return await auth_service.login(
        payload,
        client_ip=get_client_ip(request),
        user_agent=_get_user_agent(request),
    )


# ---------------------------------------------------------------------------
# Access/refresh token lifecycle
# ---------------------------------------------------------------------------


@router.post(
    "/refresh",
    response_model=TokenPairResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate a refresh token",
    description=(
        "Consume a refresh token and return a replacement token pair. The "
        "refresh credential is single-use; replay detection and affected "
        "session/family revocation are handled by TokenService. This endpoint "
        "does not require an access token."
    ),
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "The refresh token is invalid, expired, revoked or already used."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The refresh rate limit has been exceeded."
        },
    },
)
async def refresh_tokens(
    payload: RefreshTokenRequest,
    request: Request,
    token_service: TokenServiceDep,
) -> TokenPairResponse:
    """Rotate the supplied opaque refresh token."""

    return await token_service.refresh(
        payload,
        client_ip=get_client_ip(request),
    )


@router.post(
    "/logout",
    response_model=SessionRevocationResponse,
    status_code=status.HTTP_200_OK,
    summary="Log out the current session",
    description=(
        "Revoke the persisted session represented by the authenticated "
        "access token and invalidate its refresh credentials. The current "
        "access JWT is not independently denylisted; it will fail subsequent "
        "requests because authentication resolves the persisted session."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "A valid access token and active session are required."
        },
    },
)
async def logout(
    principal: CurrentPrincipal,
    session_service: SessionServiceDep,
) -> SessionRevocationResponse:
    """Revoke only the session used to authenticate this request."""

    return await session_service.logout(
        user_id=principal.user_id,
        current_session_id=principal.session.id,
    )


@router.delete(
    "/sessions",
    response_model=GlobalSessionRevocationResponse,
    status_code=status.HTTP_200_OK,
    summary="Log out all sessions",
    description=(
        "Revoke every persisted session and refresh credential belonging to "
        "the authenticated user. The current access token will no longer "
        "authenticate after the transaction commits."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "A valid access token and active session are required."
        },
    },
)
async def logout_all_sessions(
    principal: CurrentPrincipal,
    session_service: SessionServiceDep,
) -> GlobalSessionRevocationResponse:
    """Revoke all sessions belonging to the authenticated principal."""

    return await session_service.revoke_all_sessions(
        user_id=principal.user_id,
    )


# ---------------------------------------------------------------------------
# Authenticated-session management
# ---------------------------------------------------------------------------


@router.get(
    "/sessions",
    response_model=SessionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List the current user's sessions",
    description=(
        "Return a paginated session history belonging only to the "
        "authenticated user. The current session is marked in the response."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "A valid access token and active session are required."
        },
    },
)
async def list_sessions(
    principal: CurrentPrincipal,
    session_service: SessionServiceDep,
    limit: Annotated[int, Query(ge=1, le=_MAX_SESSION_PAGE_SIZE)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> SessionListResponse:
    """List only sessions owned by the authenticated user."""

    return await session_service.list_sessions(
        user_id=principal.user_id,
        limit=limit,
        offset=offset,
        current_session_id=principal.session.id,
    )


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionRevocationResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke one of the current user's sessions",
    description=(
        "Revoke a session only when it belongs to the authenticated user. "
        "A session owned by another user is treated as not found by the "
        "ownership-scoped service/repository contract."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "A valid access token and active session are required."
        },
        status.HTTP_404_NOT_FOUND: {
            "description": "The session does not exist or is not owned by this user."
        },
    },
)
async def revoke_session(
    session_id: UUID,
    principal: CurrentPrincipal,
    session_service: SessionServiceDep,
) -> SessionRevocationResponse:
    """Revoke one session through the authenticated user's ownership scope."""

    return await session_service.revoke_session(
        user_id=principal.user_id,
        session_id=session_id,
    )


# ---------------------------------------------------------------------------
# Password management
# ---------------------------------------------------------------------------


@router.post(
    "/password/change",
    response_model=None,
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Change the authenticated user's password",
    description=(
        "Require the current password, set a new password, and revoke the "
        "user's existing sessions and refresh credentials. The caller must "
        "authenticate with a currently valid access token."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "A valid access token and active session are required."
        },
        status.HTTP_400_BAD_REQUEST: {
            "description": "The current password is invalid or the new password violates policy."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The password-change rate limit has been exceeded."
        },
    },
)
async def change_password(
    payload: PasswordChangeRequest,
    request: Request,
    principal: CurrentPrincipal,
    password_service: PasswordServiceDep,
) -> Response:
    """Change the current user's password and invalidate existing sessions."""

    await password_service.change_password(
        user_id=principal.user_id,
        request=payload,
        client_ip=get_client_ip(request),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/password/reset/request",
    response_model=PasswordResetRequestResponse,
    status_code=status.HTTP_200_OK,
    summary="Request password-reset instructions",
    description=(
        "Start a password-reset workflow. The response is intentionally "
        "identical whether or not the supplied email belongs to an account, "
        "so account existence is not disclosed. Email delivery is attempted "
        "by the existing PasswordService after the token hash is committed."
    ),
    responses={
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The password-reset request rate limit has been exceeded."
        },
    },
)
async def request_password_reset(
    payload: PasswordResetRequest,
    request: Request,
    password_service: PasswordServiceDep,
) -> PasswordResetRequestResponse:
    """Request a reset email without revealing account existence."""

    return await password_service.request_password_reset(
        payload,
        client_ip=get_client_ip(request),
    )


@router.post(
    "/password/reset/confirm",
    response_model=None,
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Confirm a password reset",
    description=(
        "Consume a valid single-use reset token, replace the password, and "
        "revoke existing sessions and refresh credentials. The raw reset "
        "token is accepted only in the request body and is never placed in a URL."
    ),
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "The reset token is invalid, expired, used or the new password violates policy."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "description": "The password-reset confirmation rate limit has been exceeded."
        },
    },
)
async def confirm_password_reset(
    payload: PasswordResetConfirmRequest,
    request: Request,
    password_service: PasswordServiceDep,
) -> Response:
    """Consume a password-reset token and set the new account password."""

    await password_service.confirm_password_reset(
        payload,
        client_ip=get_client_ip(request),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
