from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import AsyncSessionLocal


logger = logging.getLogger(__name__)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:

    async with AsyncSessionLocal() as session:
        try:
            yield session
        except BaseException:
            try:
                await session.rollback()
            except BaseException as rollback_error:
                logger.error(
                    "Request-scoped database rollback failed (exception_type=%s).",
                    type(rollback_error).__name__,
                )
            raise
