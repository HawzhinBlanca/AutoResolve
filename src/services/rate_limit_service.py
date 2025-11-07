"""
Rate Limiting Service - Strategy pattern with configurable backends
Follows SRP, Strategy Pattern, and dependency injection
"""

import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Dict, Optional

from fastapi import HTTPException, Request

from src.backend.constants import (
    RATE_LIMIT_BUCKET_CLEANUP_MINUTES,
    RATE_LIMIT_DOWNLOAD_PER_MINUTE,
    RATE_LIMIT_LOGIN_PER_MINUTE,
    RATE_LIMIT_PIPELINE_PER_MINUTE,
)

logger = logging.getLogger(__name__)


class RateLimitBackend(ABC):
    """Abstract backend for rate limit storage"""

    @abstractmethod
    def increment(self, key: str) -> int:
        """Increment counter for key, return new count"""
        pass

    @abstractmethod
    def get_count(self, key: str) -> int:
        """Get current count for key"""
        pass

    @abstractmethod
    def cleanup_expired(self) -> int:
        """Remove expired keys, return count removed"""
        pass


class InMemoryRateLimitBackend(RateLimitBackend):
    """
    Thread-safe in-memory rate limit backend.
    Suitable for single-instance deployments.
    """

    def __init__(self, cleanup_age_minutes: int = RATE_LIMIT_BUCKET_CLEANUP_MINUTES):
        self._storage: Dict[str, int] = {}
        self._lock = threading.Lock()
        self.cleanup_age_minutes = cleanup_age_minutes

    def increment(self, key: str) -> int:
        """Atomically increment counter"""
        with self._lock:
            self._storage[key] = self._storage.get(key, 0) + 1
            return self._storage[key]

    def get_count(self, key: str) -> int:
        """Get current count (thread-safe)"""
        with self._lock:
            return self._storage.get(key, 0)

    def cleanup_expired(self) -> int:
        """Remove old buckets (minute-based keys)"""
        current_minute = int(time.time() // 60)
        keys_to_delete = []

        with self._lock:
            for key in list(self._storage.keys()):
                # Extract minute from key (format: "action:client:minute")
                try:
                    parts = key.split(":")
                    if len(parts) >= 3:
                        bucket_minute = int(parts[-1])
                        age_minutes = current_minute - bucket_minute
                        if age_minutes > self.cleanup_age_minutes:
                            keys_to_delete.append(key)
                except (ValueError, IndexError):
                    # Invalid key format, clean it up
                    keys_to_delete.append(key)

            for key in keys_to_delete:
                del self._storage[key]

        if keys_to_delete:
            logger.debug(f"Cleaned up {len(keys_to_delete)} expired rate limit buckets")

        return len(keys_to_delete)

    def clear(self) -> None:
        """Reset all counters (primarily for tests)."""
        with self._lock:
            self._storage.clear()


class RateLimitStrategy:
    """Strategy for rate limiting configuration"""

    def __init__(self, name: str, limit: int, window_seconds: int = 60):
        self.name = name
        self.limit = limit
        self.window_seconds = window_seconds

    def generate_key(self, client_id: str) -> str:
        """Generate rate limit key for client"""
        current_bucket = int(time.time() // self.window_seconds)
        return f"{self.name}:{client_id}:{current_bucket}"

    @property
    def max_requests(self) -> int:
        """Backward compatible alias used by legacy tests."""
        return self.limit


class RateLimiter:
    """
    Main rate limiter with configurable strategies and backends.
    Supports dependency injection for testing and scaling.
    """

    def __init__(self, backend: Optional[RateLimitBackend] = None):
        self.backend = backend or InMemoryRateLimitBackend()
        self._strategies: Dict[str, RateLimitStrategy] = {}
        self._register_default_strategies()

    def _register_default_strategies(self) -> None:
        """Register default rate limit strategies"""
        self.register_strategy("pipeline_start", RATE_LIMIT_PIPELINE_PER_MINUTE, 60)
        self.register_strategy("auth_login", RATE_LIMIT_LOGIN_PER_MINUTE, 60)
        self.register_strategy("download", RATE_LIMIT_DOWNLOAD_PER_MINUTE, 60)

    def register_strategy(self, name: str, limit: int, window_seconds: int = 60) -> None:
        """Register a new rate limit strategy"""
        self._strategies[name] = RateLimitStrategy(name, limit, window_seconds)
        logger.info(
            f"Registered rate limit strategy: {name} ({limit} requests / {window_seconds}s)"
        )

    def check_rate_limit(self, client_id: str, strategy_name: str) -> None:
        """
        Check rate limit for client and strategy.

        Args:
            client_id: Unique client identifier (IP, user ID, etc.)
            strategy_name: Name of rate limit strategy to apply

        Raises:
            HTTPException: If rate limit exceeded
        """
        strategy = self._strategies.get(strategy_name)
        if not strategy:
            logger.warning(f"Unknown rate limit strategy: {strategy_name}")
            return  # Fail open

        # Cleanup old buckets periodically
        self.backend.cleanup_expired()

        # Generate key and check limit
        key = strategy.generate_key(client_id)
        current_count = self.backend.get_count(key)

        if current_count >= strategy.limit:
            logger.warning(
                f"Rate limit exceeded for {client_id} on strategy '{strategy_name}': "
                f"{current_count}/{strategy.limit}",
                extra={
                    "client_id": client_id,
                    "strategy": strategy_name,
                    "current_count": current_count,
                    "limit": strategy.limit,
                },
            )
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {strategy.limit} requests per {strategy.window_seconds} seconds",
            )

        # Increment counter
        new_count = self.backend.increment(key)
        logger.debug(
            f"Rate limit check passed for {client_id} on '{strategy_name}': {new_count}/{strategy.limit}"
        )

    def get_client_id(self, request: Request) -> str:
        """
        Extract client identifier from request.
        Uses multiple fallback methods for robustness.
        """
        # Try slowapi's get_remote_address if available
        try:
            from slowapi.util import get_remote_address

            return get_remote_address(request)
        except ImportError:
            pass

        # Fallback to request client
        if request.client and request.client.host:
            return request.client.host

        # Last resort: unknown client (should rarely happen)
        logger.warning("Could not determine client ID for rate limiting")
        return "unknown"

    def reset(self) -> None:
        """Clear all rate limit counters (test helper)."""
        if hasattr(self.backend, "clear"):
            try:
                self.backend.clear()
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug(f"Failed to clear rate limiter backend: {exc}")


# Singleton instance for application-wide use
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """
    Get or create singleton rate limiter.
    Suitable for FastAPI dependency injection.
    """
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter()
    return _rate_limiter


def rate_limit(strategy_name: str):
    """
    Dependency for FastAPI endpoints to enforce rate limiting.

    Usage:
        @app.post("/api/endpoint", dependencies=[Depends(rate_limit("strategy_name"))])
        async def endpoint():
            ...
    """

    def _check_rate_limit(request: Request) -> None:
        limiter = get_rate_limiter()
        client_id = limiter.get_client_id(request)
        limiter.check_rate_limit(client_id, strategy_name)

    return _check_rate_limit
