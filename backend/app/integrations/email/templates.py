"""Safe HTML and plain-text templates for authentication email.

The templates are deliberately provider-independent. They produce immutable
``EmailContent`` values and do not send messages, access the database, or
consume authentication tokens.

Important endpoint contract:
Email clients, security scanners, and link-preview services may automatically
open links. The GET routes referenced below must therefore be read-only and
must never consume or mutate a one-time token. They should render a confirmation
page. The user-confirmed action must submit the token in a POST request body.
"""

from __future__ import annotations

import re
from urllib.parse import urlencode, urlsplit, urlunsplit

from jinja2 import Environment, select_autoescape
from pydantic import EmailStr, TypeAdapter, ValidationError

from app.integrations.email.base import EmailContent


_TEMPLATE_ENVIRONMENT = Environment(
    autoescape=select_autoescape(
        enabled_extensions=("html", "htm", "xml"),
        default_for_string=True,
    ),
    trim_blocks=True,
    lstrip_blocks=True,
    auto_reload=False,
)

_EMAIL_ADAPTER = TypeAdapter(EmailStr)
_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,8192}$")
_ALLOWED_SCHEMES = frozenset({"http", "https"})

_VERIFICATION_SUBJECT = "Verify your email address"
_PASSWORD_RESET_SUBJECT = "Reset your password"
_EMAIL_CHANGE_SUBJECT = "Confirm your new email address"

_VERIFICATION_HTML = _TEMPLATE_ENVIRONMENT.from_string(
    """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <title>{{ subject }}</title>
</head>
<body style="margin:0;padding:24px;background:#f5f7fa;color:#172033;font-family:Arial,Helvetica,sans-serif;line-height:1.6;">
  <main style="max-width:560px;margin:0 auto;padding:32px;background:#ffffff;border:1px solid #e5e9f0;border-radius:12px;">
    <p style="margin:0 0 12px;color:#526078;font-size:13px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;">{{ app_name }}</p>
    <h1 style="margin:0 0 16px;font-size:24px;line-height:1.25;">Verify your email address</h1>
    <p style="margin:0 0 24px;">Confirm this email address to finish creating your account.</p>
    <p style="margin:0 0 24px;">
      <a href="{{ action_url }}" rel="noopener noreferrer" style="display:inline-block;padding:12px 20px;border-radius:8px;background:#2457d6;color:#ffffff;text-decoration:none;font-weight:700;">Verify email address</a>
    </p>
    <p style="margin:0 0 8px;">This link expires in {{ expires_in_minutes }} minutes.</p>
    <p style="margin:0 0 8px;color:#526078;font-size:13px;">If the button does not work, copy and paste this URL into your browser:</p>
    <p style="margin:0 0 24px;overflow-wrap:anywhere;font-size:13px;"><a href="{{ action_url }}" rel="noopener noreferrer">{{ action_url }}</a></p>
    <p style="margin:0;color:#526078;font-size:13px;">If you did not create this account, you can safely ignore this email.</p>
  </main>
</body>
</html>"""
)

_VERIFICATION_TEXT = _TEMPLATE_ENVIRONMENT.from_string(
    """{{ app_name }}

Verify your email address

Confirm this email address to finish creating your account:
{{ action_url }}

This link expires in {{ expires_in_minutes }} minutes.
If you did not create this account, you can safely ignore this email.
"""
)

_EMAIL_CHANGE_HTML = _TEMPLATE_ENVIRONMENT.from_string(
    """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <title>{{ subject }}</title>
</head>
<body style="margin:0;padding:24px;background:#f5f7fa;color:#172033;font-family:Arial,Helvetica,sans-serif;line-height:1.6;">
  <main style="max-width:560px;margin:0 auto;padding:32px;background:#ffffff;border:1px solid #e5e9f0;border-radius:12px;">
    <p style="margin:0 0 12px;color:#526078;font-size:13px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;">{{ app_name }}</p>
    <h1 style="margin:0 0 16px;font-size:24px;line-height:1.25;">Confirm your new email address</h1>
    <p style="margin:0 0 24px;">We received a request to change the email address on your account to {{ recipient }}.</p>
    <p style="margin:0 0 24px;">
      <a href="{{ action_url }}" rel="noopener noreferrer" style="display:inline-block;padding:12px 20px;border-radius:8px;background:#2457d6;color:#ffffff;text-decoration:none;font-weight:700;">Confirm new email address</a>
    </p>
    <p style="margin:0 0 8px;">This link expires in {{ expires_in_minutes }} minutes and can be used only once.</p>
    <p style="margin:0;color:#526078;font-size:13px;">If you did not request this change, ignore this message. Your current email address will remain unchanged.</p>
  </main>
</body>
</html>"""
)

_EMAIL_CHANGE_TEXT = _TEMPLATE_ENVIRONMENT.from_string(
    """{{ app_name }}

Confirm your new email address

We received a request to change your account email to {{ recipient }}.
{{ action_url }}

This link expires in {{ expires_in_minutes }} minutes and can be used only once.
If you did not request this change, ignore this message. Your current email address will remain unchanged.
"""
)

_PASSWORD_RESET_HTML = _TEMPLATE_ENVIRONMENT.from_string(
    """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <title>{{ subject }}</title>
</head>
<body style="margin:0;padding:24px;background:#f5f7fa;color:#172033;font-family:Arial,Helvetica,sans-serif;line-height:1.6;">
  <main style="max-width:560px;margin:0 auto;padding:32px;background:#ffffff;border:1px solid #e5e9f0;border-radius:12px;">
    <p style="margin:0 0 12px;color:#526078;font-size:13px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;">{{ app_name }}</p>
    <h1 style="margin:0 0 16px;font-size:24px;line-height:1.25;">Reset your password</h1>
    <p style="margin:0 0 24px;">We received a request to reset the password for your account. Use the link below to continue.</p>
    <p style="margin:0 0 24px;">
      <a href="{{ action_url }}" rel="noopener noreferrer" style="display:inline-block;padding:12px 20px;border-radius:8px;background:#2457d6;color:#ffffff;text-decoration:none;font-weight:700;">Reset password</a>
    </p>
    <p style="margin:0 0 8px;">This link expires in {{ expires_in_minutes }} minutes and can be used only once.</p>
    <p style="margin:0 0 8px;color:#526078;font-size:13px;">If the button does not work, copy and paste this URL into your browser:</p>
    <p style="margin:0 0 24px;overflow-wrap:anywhere;font-size:13px;"><a href="{{ action_url }}" rel="noopener noreferrer">{{ action_url }}</a></p>
    <p style="margin:0;color:#526078;font-size:13px;">If you did not request a password reset, ignore this email. Your password will not change unless the reset flow is completed.</p>
  </main>
</body>
</html>"""
)

_PASSWORD_RESET_TEXT = _TEMPLATE_ENVIRONMENT.from_string(
    """{{ app_name }}

Reset your password

We received a request to reset the password for your account. Use this link to continue:
{{ action_url }}

This link expires in {{ expires_in_minutes }} minutes and can be used only once.
If you did not request a password reset, ignore this email. Your password will not change unless the reset flow is completed.
"""
)


def _validate_token(token: str) -> str:
    """Accept only the URL-safe opaque tokens generated by the Auth layer."""

    if not isinstance(token, str) or not _TOKEN_PATTERN.fullmatch(token):
        raise ValueError("token must be a valid URL-safe opaque token.")
    return token


def _validate_base_url(base_url: str):
    """Parse and validate an absolute application base URL."""

    if not isinstance(base_url, str) or not base_url or base_url != base_url.strip():
        raise ValueError("base_url must be a non-empty, trimmed URL string.")
    if any(ord(character) < 32 or ord(character) == 127 for character in base_url):
        raise ValueError("base_url must not contain control characters.")
    if "\\" in base_url:
        raise ValueError("base_url must not contain backslashes.")

    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("base_url must be a valid absolute HTTP(S) URL.") from None

    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc or not hostname:
        raise ValueError("base_url must be an absolute HTTP(S) URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain URL credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain a query or fragment.")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("base_url contains an invalid port.")
    if any(part in {".", ".."} for part in parsed.path.split("/")):
        raise ValueError("base_url path must not contain dot segments.")

    return parsed


def _build_action_url(base_url: str, *, path: str, token: str) -> str:
    """Build a fixed same-origin action URL with a URL-encoded token.

    The path is an internal constant supplied by this module, never caller
    input. Tokens are placed in the query string to match the current backend
    action-route contract. Consequently, reverse proxies and application
    access logs must redact the ``token`` query parameter. GET handlers must
    remain read-only; token consumption belongs to an explicit POST body.
    """

    raw_token = _validate_token(token)
    parsed = _validate_base_url(base_url)

    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise ValueError("action path must be an absolute application path.")
    if "?" in path or "#" in path or "\\" in path:
        raise ValueError("action path must not contain query, fragment or backslash.")

    base_path = parsed.path.rstrip("/")
    normalized_path = f"{base_path}{path}"
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc,
            normalized_path,
            urlencode({"token": raw_token}),
            "",
        )
    )


def build_verification_url(base_url: str, token: str) -> str:
    """Build the account-verification landing-page URL."""

    return _build_action_url(
        base_url,
        path="/api/v1/auth/verify-email",
        token=token,
    )


def build_password_reset_url(base_url: str, token: str) -> str:
    """Build the password-reset landing-page URL."""

    return _build_action_url(
        base_url,
        path="/api/v1/auth/reset-password",
        token=token,
    )


def build_email_change_verification_url(base_url: str, token: str) -> str:
    """Build the email-change confirmation landing-page URL."""

    return _build_action_url(
        base_url,
        path="/api/v1/auth/verify-email-change",
        token=token,
    )


def _validate_template_context(
    *,
    app_name: str,
    expires_in_minutes: int,
) -> tuple[str, int]:
    if not isinstance(app_name, str):
        raise TypeError("app_name must be a string.")
    normalized_app_name = app_name.strip()
    if not normalized_app_name:
        raise ValueError("app_name must not be empty.")
    if len(normalized_app_name) > 120:
        raise ValueError("app_name exceeds the supported length.")
    if any(ord(character) < 32 or ord(character) == 127 for character in normalized_app_name):
        raise ValueError("app_name must not contain control characters.")

    if (
        isinstance(expires_in_minutes, bool)
        or not isinstance(expires_in_minutes, int)
        or expires_in_minutes <= 0
    ):
        raise ValueError("expires_in_minutes must be a positive integer.")
    if expires_in_minutes > 525_600:
        raise ValueError("expires_in_minutes exceeds the supported maximum.")

    return normalized_app_name, expires_in_minutes


def _validate_recipient(recipient: str) -> str:
    if not isinstance(recipient, str) or not recipient.strip():
        raise ValueError("recipient must be a valid email address.")
    try:
        return str(_EMAIL_ADAPTER.validate_python(recipient.strip()))
    except ValidationError:
        raise ValueError("recipient must be a valid email address.") from None


def render_verification_email(
    *,
    token: str,
    base_url: str,
    app_name: str,
    expires_in_minutes: int,
) -> EmailContent:
    """Render HTML and plain-text account-verification content."""

    normalized_app_name, expiry = _validate_template_context(
        app_name=app_name,
        expires_in_minutes=expires_in_minutes,
    )
    action_url = build_verification_url(base_url, token)
    context = {
        "subject": _VERIFICATION_SUBJECT,
        "app_name": normalized_app_name,
        "action_url": action_url,
        "expires_in_minutes": expiry,
    }
    return EmailContent(
        subject=_VERIFICATION_SUBJECT,
        html=_VERIFICATION_HTML.render(**context),
        text=_VERIFICATION_TEXT.render(**context),
    )


def render_password_reset_email(
    *,
    token: str,
    base_url: str,
    app_name: str,
    expires_in_minutes: int,
) -> EmailContent:
    """Render HTML and plain-text password-reset content."""

    normalized_app_name, expiry = _validate_template_context(
        app_name=app_name,
        expires_in_minutes=expires_in_minutes,
    )
    action_url = build_password_reset_url(base_url, token)
    context = {
        "subject": _PASSWORD_RESET_SUBJECT,
        "app_name": normalized_app_name,
        "action_url": action_url,
        "expires_in_minutes": expiry,
    }
    return EmailContent(
        subject=_PASSWORD_RESET_SUBJECT,
        html=_PASSWORD_RESET_HTML.render(**context),
        text=_PASSWORD_RESET_TEXT.render(**context),
    )


def render_email_change_verification_email(
    *,
    token: str,
    recipient: str,
    base_url: str,
    app_name: str,
    expires_in_minutes: int,
) -> EmailContent:
    """Render proof-of-control content for a proposed new email address."""

    normalized_app_name, expiry = _validate_template_context(
        app_name=app_name,
        expires_in_minutes=expires_in_minutes,
    )
    normalized_recipient = _validate_recipient(recipient)
    action_url = build_email_change_verification_url(base_url, token)
    context = {
        "subject": _EMAIL_CHANGE_SUBJECT,
        "app_name": normalized_app_name,
        "recipient": normalized_recipient,
        "action_url": action_url,
        "expires_in_minutes": expiry,
    }
    return EmailContent(
        subject=_EMAIL_CHANGE_SUBJECT,
        html=_EMAIL_CHANGE_HTML.render(**context),
        text=_EMAIL_CHANGE_TEXT.render(**context),
    )


__all__ = [
    "build_email_change_verification_url",
    "build_password_reset_url",
    "build_verification_url",
    "render_email_change_verification_email",
    "render_password_reset_email",
    "render_verification_email",
]
