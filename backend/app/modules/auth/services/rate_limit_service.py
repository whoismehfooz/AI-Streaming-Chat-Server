"""PostgreSQL-backed rate limiting for sensitive authentication workflows.

The service implements GCRA with atomic PostgreSQL UPSERTs. Each enforcement
uses an independent AsyncSession/transaction so business-transaction rollback
cannot refund consumed quota. Only HMAC-SHA-256 identifier digests are stored.
Database failures fail closed. Expired-row cleanup is a bounded maintenance
operation and must not run in request handlers.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from types import MappingProxyType
from typing import Callable, Final

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.exceptions.authentication import AuthenticationRateLimitExceededException
from app.modules.auth.repositories.rate_limit_repository import (
    AuthenticationRateLimitRepository,
)


class AuthenticationRateLimitOperation(StrEnum):
    """Sensitive authentication operations protected by the limiter."""

    REGISTRATION = "registration"
    LOGIN = "login"
    PASSWORD_RESET = "password_reset"
    PASSWORD_RESET_CONFIRM = "password_reset_confirm"
    PASSWORD_CHANGE = "password_change"
    EMAIL_VERIFICATION = "email_verification"
    EMAIL_CHANGE = "email_change"
    TOKEN_REFRESH = "token_refresh"


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    """GCRA policy expressed as a sustained rate and maximum burst."""

    limit: int
    window_seconds: int
    burst_capacity: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("limit", self.limit),
            ("window_seconds", self.window_seconds),
            ("burst_capacity", self.burst_capacity),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer.")
        if self.burst_capacity > self.limit:
            raise ValueError("burst_capacity cannot exceed limit.")
        if self.emission_interval <= timedelta(0):
            raise ValueError("The resulting emission interval must be positive.")

    @property
    def emission_interval(self) -> timedelta:
        return timedelta(seconds=self.window_seconds / self.limit)

    @property
    def burst_tolerance(self) -> timedelta:
        return self.emission_interval * (self.burst_capacity - 1)


# These are conservative starting policies, not universal production tuning.
# Adjust them using observed legitimate traffic, abuse patterns and support data.
_DEFAULT_POLICIES = {
    AuthenticationRateLimitOperation.REGISTRATION: {
        "ip": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=5),
    },
    AuthenticationRateLimitOperation.LOGIN: {
        "ip": RateLimitRule(limit=20, window_seconds=900, burst_capacity=10),
        "identity": RateLimitRule(limit=10, window_seconds=900, burst_capacity=5),
    },
    AuthenticationRateLimitOperation.PASSWORD_RESET: {
        "ip": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=3),
        "identity": RateLimitRule(limit=3, window_seconds=3_600, burst_capacity=2),
    },
    AuthenticationRateLimitOperation.PASSWORD_RESET_CONFIRM: {
        "ip": RateLimitRule(limit=10, window_seconds=3_600, burst_capacity=5),
        "identity": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=3),
    },
    AuthenticationRateLimitOperation.PASSWORD_CHANGE: {
        "ip": RateLimitRule(limit=10, window_seconds=3_600, burst_capacity=5),
        "user_id": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=3),
    },
    AuthenticationRateLimitOperation.EMAIL_VERIFICATION: {
        "ip": RateLimitRule(limit=10, window_seconds=3_600, burst_capacity=5),
        "identity": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=3),
    },
    AuthenticationRateLimitOperation.EMAIL_CHANGE: {
        "ip": RateLimitRule(limit=5, window_seconds=3_600, burst_capacity=3),
        "identity": RateLimitRule(limit=3, window_seconds=3_600, burst_capacity=2),
    },
    AuthenticationRateLimitOperation.TOKEN_REFRESH: {
        "ip": RateLimitRule(limit=60, window_seconds=3_600, burst_capacity=15),
        "identity": RateLimitRule(limit=30, window_seconds=3_600, burst_capacity=10),
    },
}

DEFAULT_AUTH_RATE_LIMIT_POLICIES: Final[Mapping[AuthenticationRateLimitOperation, Mapping[str, RateLimitRule]]] = MappingProxyType(
    {
        operation: MappingProxyType(dict(dimensions))
        for operation, dimensions in _DEFAULT_POLICIES.items()
    }
)

_SCOPE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_IDENTITY_DIMENSIONS: Final[frozenset[str]] = frozenset(
    {"email", "user_id", "session_id", "identity"}
)
_MAX_IDENTIFIER_LENGTH: Final[int] = 512
_HMAC_CONTEXT: Final[bytes] = b"ai-streaming-chat-server:auth-rate-limit-key:v1"


def get_client_ip(request: Request) -> str:
    """Return the socket peer IP; forwarding headers are not trusted here."""

    if not isinstance(request, Request):
        raise TypeError("request must be a FastAPI Request instance.")
    if request.client is None or not request.client.host:
        raise ValueError("A client IP address is required for rate limiting.")
    try:
        return str(ipaddress.ip_address(request.client.host))
    except ValueError as exc:
        raise ValueError("The request client address is not a valid IP address.") from exc


class AuthenticationRateLimiter:
    """Enforce shared, multi-dimensional authentication limits in PostgreSQL."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
        policies: Mapping[
            AuthenticationRateLimitOperation | str,
            Mapping[str, RateLimitRule],
        ] | None = None,
        hash_secret: str | bytes | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not callable(session_factory):
            raise TypeError("session_factory must be callable.")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable.")
        self._session_factory = session_factory
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._policies = self._freeze_and_validate_policies(
            policies if policies is not None else DEFAULT_AUTH_RATE_LIMIT_POLICIES
        )
        self._hash_secret = self._resolve_hash_secret(hash_secret)

    @staticmethod
    def _resolve_hash_secret(secret: str | bytes | None) -> bytes:
        """Use a dedicated HMAC secret or a domain-separated dev fallback."""

        if secret is None:
            configured_secret = settings.AUTH_RATE_LIMIT_HMAC_SECRET
            if configured_secret is not None:
                secret_bytes = configured_secret.get_secret_value().encode("utf-8")
            else:
                jwt_secret = settings.JWT_SECRET_KEY.get_secret_value().encode("utf-8")
                secret_bytes = hmac.new(
                    jwt_secret,
                    _HMAC_CONTEXT,
                    hashlib.sha256,
                ).digest()
        elif isinstance(secret, str):
            secret_bytes = secret.encode("utf-8")
        elif isinstance(secret, bytes):
            secret_bytes = secret
        else:
            raise TypeError("hash_secret must be a string, bytes, or None.")

        if len(secret_bytes) < 32:
            raise ValueError("Rate-limit HMAC secret must contain at least 32 bytes.")
        return secret_bytes

    @staticmethod
    def _utc_now(value: datetime) -> datetime:
        if not isinstance(value, datetime):
            raise TypeError("The rate-limit clock must return a datetime instance.")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("The rate-limit clock must return a timezone-aware datetime.")
        return value.astimezone(timezone.utc)

    @classmethod
    def _freeze_and_validate_policies(
        cls,
        policies: Mapping[
            AuthenticationRateLimitOperation | str,
            Mapping[str, RateLimitRule],
        ],
    ) -> Mapping[AuthenticationRateLimitOperation, Mapping[str, RateLimitRule]]:
        if not isinstance(policies, Mapping) or not policies:
            raise ValueError("At least one authentication rate-limit policy is required.")

        normalized: dict[AuthenticationRateLimitOperation, Mapping[str, RateLimitRule]] = {}
        for operation, dimensions in policies.items():
            try:
                resolved_operation = AuthenticationRateLimitOperation(operation)
            except (TypeError, ValueError) as exc:
                raise ValueError("A rate-limit policy uses an unknown operation.") from exc
            if resolved_operation in normalized:
                raise ValueError("Duplicate rate-limit operation in policy mapping.")
            if not isinstance(dimensions, Mapping) or not dimensions:
                raise ValueError(
                    f"Rate-limit operation {resolved_operation.value!r} has no dimensions."
                )

            copied_dimensions: dict[str, RateLimitRule] = {}
            for dimension, rule in dimensions.items():
                if not isinstance(dimension, str) or not _SCOPE_PATTERN.fullmatch(dimension):
                    raise ValueError(f"Invalid rate-limit dimension name: {dimension!r}.")
                if not isinstance(rule, RateLimitRule):
                    raise TypeError("Every rate-limit policy value must be RateLimitRule.")
                copied_dimensions[dimension] = rule
            normalized[resolved_operation] = MappingProxyType(copied_dimensions)

        return MappingProxyType(normalized)

    @staticmethod
    def _normalize_identifier(dimension: str, identifier: str) -> str:
        if not isinstance(identifier, str):
            raise TypeError("Rate-limit identifiers must be strings.")
        normalized = identifier.strip()
        if not normalized:
            raise ValueError("Rate-limit identifiers cannot be empty.")
        if len(normalized) > _MAX_IDENTIFIER_LENGTH:
            raise ValueError("Rate-limit identifiers exceed the supported length.")

        if dimension == "ip":
            try:
                return str(ipaddress.ip_address(normalized))
            except ValueError as exc:
                raise ValueError("The IP rate-limit identifier is invalid.") from exc
        if dimension == "email" or dimension in _IDENTITY_DIMENSIONS:
            return normalized.casefold()
        return normalized

    def _hash_identifier(self, scope: str, identifier: str) -> str:
        message = f"{scope}\0{identifier}".encode("utf-8")
        return hmac.new(self._hash_secret, message, hashlib.sha256).hexdigest()

    async def enforce(
        self,
        operation: AuthenticationRateLimitOperation | str,
        *,
        identifiers: Mapping[str, str],
    ) -> None:
        """Consume every configured dimension or raise a non-disclosing 429."""

        try:
            resolved_operation = AuthenticationRateLimitOperation(operation)
        except (TypeError, ValueError) as exc:
            raise ValueError("Unsupported authentication rate-limit operation.") from exc

        rules = self._policies.get(resolved_operation)
        if not rules:
            raise ValueError("No rate-limit policy is configured for this operation.")
        if not isinstance(identifiers, Mapping):
            raise TypeError("identifiers must be a mapping of dimensions to strings.")

        required_dimensions = set(rules)
        supplied_dimensions = set(identifiers)
        missing_dimensions = required_dimensions - supplied_dimensions
        unexpected_dimensions = supplied_dimensions - required_dimensions
        if missing_dimensions:
            raise ValueError(
                "Missing required rate-limit identifier dimension(s): "
                + ", ".join(sorted(missing_dimensions))
            )
        if unexpected_dimensions:
            raise ValueError(
                "Unexpected rate-limit identifier dimension(s): "
                + ", ".join(sorted(str(value) for value in unexpected_dimensions))
            )

        normalized_identifiers = {
            dimension: self._normalize_identifier(dimension, identifiers[dimension])
            for dimension in rules
        }
        now = self._utc_now(self._clock())
        blocked_retry_after = 0

        # This independent session ensures later business rollback cannot
        # refund a quota already consumed by the request.
        async with self._session_factory() as session:
            async with session.begin():
                repository = AuthenticationRateLimitRepository(session)
                for dimension, rule in rules.items():
                    scope = f"auth.{resolved_operation.value}.{dimension}"
                    key_hash = self._hash_identifier(
                        scope,
                        normalized_identifiers[dimension],
                    )
                    allowed, theoretical_arrival_time = await repository.consume(
                        scope=scope,
                        key_hash=key_hash,
                        now=now,
                        emission_interval=rule.emission_interval,
                        burst_tolerance=rule.burst_tolerance,
                    )
                    if not allowed:
                        retry_after = math.ceil(
                            (
                                theoretical_arrival_time
                                - rule.burst_tolerance
                                - now
                            ).total_seconds()
                        )
                        blocked_retry_after = max(
                            blocked_retry_after,
                            max(1, retry_after),
                        )

        if blocked_retry_after:
            raise AuthenticationRateLimitExceededException(
                retry_after_seconds=blocked_retry_after,
            )

    async def delete_expired(self, *, batch_size: int = 1_000) -> int:
        """Delete one bounded batch of expired rows for scheduled maintenance."""

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        now = self._utc_now(self._clock())
        async with self._session_factory() as session:
            async with session.begin():
                repository = AuthenticationRateLimitRepository(session)
                return await repository.delete_expired(
                    now=now,
                    batch_size=batch_size,
                )


__all__ = [
    "AuthenticationRateLimitOperation",
    "AuthenticationRateLimiter",
    "DEFAULT_AUTH_RATE_LIMIT_POLICIES",
    "RateLimitRule",
    "get_client_ip",
]
