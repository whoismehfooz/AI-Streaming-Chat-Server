"""Provider-neutral contracts for transactional authentication email.

Application services depend on these contracts rather than on a provider SDK.
The concrete delivery adapter is responsible for translating provider-specific
responses and failures into this module's stable interface.

Security and lifecycle rules:
- Raw one-time tokens may be included in message content because recipients
  need them to complete the requested action. They must never be logged.
- Provider exceptions must be normalized without retaining raw provider
  response bodies, request payloads, recipient addresses, or tokens.
- Delivery is awaited by the calling request/service workflow. This module
  does not create background tasks, queues, implicit retries, or transactions.
- Email action endpoints must not consume tokens on GET. Email security
  scanners and link previews routinely open links automatically. GET should
  display a confirmation/landing page; the actual token-consuming operation
  must be an explicit POST with the token in its request body.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


_SAFE_OPERATION = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_PROVIDER_CODE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_SUBJECT_LENGTH = 998
_MAX_HTML_LENGTH = 2_000_000
_MAX_TEXT_LENGTH = 2_000_000


@dataclass(frozen=True, slots=True)
class EmailContent:
    """Validated, fully rendered email content independent of any provider."""

    subject: str
    html: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str):
            raise TypeError("Email subject must be a string.")
        if not isinstance(self.html, str):
            raise TypeError("Email HTML body must be a string.")
        if not isinstance(self.text, str):
            raise TypeError("Email text body must be a string.")

        subject = self.subject.strip()
        html = self.html.strip()
        text = self.text.strip()

        if not subject:
            raise ValueError("Email subject must not be empty.")
        if len(subject) > _MAX_SUBJECT_LENGTH:
            raise ValueError("Email subject exceeds the supported length.")
        if any(character in subject for character in ("\r", "\n", "\x00")):
            raise ValueError("Email subject must not contain control characters.")
        if not html:
            raise ValueError("Email HTML body must not be empty.")
        if not text:
            raise ValueError("Email text body must not be empty.")
        if len(html) > _MAX_HTML_LENGTH:
            raise ValueError("Email HTML body exceeds the supported length.")
        if len(text) > _MAX_TEXT_LENGTH:
            raise ValueError("Email text body exceeds the supported length.")


class EmailProviderError(RuntimeError):
    """Safe provider-neutral email-delivery failure.

    ``operation`` is a fixed internal operation label. ``provider_code`` is
    optional and may contain only a short provider error identifier, never a
    provider message, response body, request ID containing user data, or
    arbitrary exception text. ``retryable`` is advisory; callers decide
    whether a user-visible retry is appropriate. This integration does not
    retry automatically.
    """

    def __init__(
        self,
        *,
        operation: str,
        provider_code: str | None = None,
        retryable: bool = False,
    ) -> None:
        if not isinstance(operation, str) or not _SAFE_OPERATION.fullmatch(operation):
            raise ValueError("operation must be a safe internal identifier.")
        if provider_code is not None:
            if (
                not isinstance(provider_code, str)
                or not _SAFE_PROVIDER_CODE.fullmatch(provider_code)
            ):
                raise ValueError("provider_code must be a short safe identifier.")
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be a boolean.")

        self.operation = operation
        self.provider_code = provider_code
        self.retryable = retryable
        super().__init__(f"Email delivery failed during {operation}.")


@runtime_checkable
class VerificationEmailSender(Protocol):
    """Delivery contract consumed by ``EmailVerificationService``."""

    async def send_verification_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        """Deliver an account-verification token to ``recipient``."""
        ...


@runtime_checkable
class EmailChangeVerificationEmailSender(Protocol):
    """Delivery contract for proving control of a proposed new email address."""

    async def send_email_change_verification_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        """Deliver an email-change confirmation token to the new address."""
        ...


@runtime_checkable
class PasswordResetEmailSender(Protocol):
    """Delivery contract consumed by ``PasswordService``."""

    async def send_password_reset_email(
        self,
        *,
        recipient: str,
        token: str,
    ) -> None:
        """Deliver a password-reset token to ``recipient``."""
        ...


@runtime_checkable
class AuthEmailSender(
    VerificationEmailSender,
    EmailChangeVerificationEmailSender,
    PasswordResetEmailSender,
    Protocol,
):
    """Combined provider-neutral contract for all authentication email flows."""


__all__ = [
    "AuthEmailSender",
    "EmailChangeVerificationEmailSender",
    "EmailContent",
    "EmailProviderError",
    "PasswordResetEmailSender",
    "VerificationEmailSender",
]
