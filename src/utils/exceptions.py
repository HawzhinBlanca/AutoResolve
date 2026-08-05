"""
Compatibility layer for legacy exception imports.

Historically, exception types lived under ``src.utils.exceptions``.
The canonical implementations now live in ``src.backend.errors``.
This module re-exports those classes and keeps the ``handle_errors``
decorator aligned with the centralized error handler.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar, cast

from fastapi import HTTPException

from src.backend.errors import AutoResolveException, ErrorCategory

logger = logging.getLogger(__name__)

AutoResolveError = AutoResolveException
BackendError = AutoResolveException  # Compatibility alias
AuthenticationError = AutoResolveException
ProcessingError = AutoResolveException
RateLimitError = AutoResolveException
ValidationError = AutoResolveException



class SecurityError(AutoResolveException):
    """Compatibility wrapper that maps to the centralized error hierarchy."""

    def __init__(
        self, message: str = "Security violation detected", details: Optional[Dict[str, Any]] = None
    ):
        safe_details = details or {}
        super().__init__(
            message="Security check failed" if safe_details else message,
            category=ErrorCategory.AUTHORIZATION,
            details=safe_details,
            status_code=403,
        )
        if safe_details:
            logger.error("Security error: %s - details: %s", message, safe_details)


_AsyncCallable = TypeVar("_AsyncCallable", bound=Callable[..., Awaitable[Any]])


def handle_errors(default_status: int = 500) -> Callable[[_AsyncCallable], _AsyncCallable]:
    """
    Decorator for consistent error handling that delegates to ErrorHandler.

    Routes that previously relied on the legacy decorator can keep using it
    while responses are now shaped by ``backend.errors``.
    """

    def decorator(func: _AsyncCallable) -> _AsyncCallable:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await func(*args, **kwargs)
            except AutoResolveException as exc:
                raise exc.to_http_exception()
            except HTTPException:
                raise
            except Exception as exc:  # pragma: no cover - defensive guard
                logger.error("Unexpected error in %s: %s", func.__name__, exc, exc_info=True)
                raise HTTPException(
                    status_code=default_status,
                    detail="An unexpected error occurred",
                )

        return cast(_AsyncCallable, wrapper)

    return decorator
