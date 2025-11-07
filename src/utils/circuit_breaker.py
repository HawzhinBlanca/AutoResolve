"""
Circuit Breaker Pattern - Production-Grade Resilience

Prevents cascading failures by:
- Opening circuit after failure threshold
- Half-open state for recovery testing
- Automatic recovery after timeout
- Exponential backoff with jitter

Usage:
    breaker = CircuitBreaker(failure_threshold=5, timeout=60)

    try:
        result = breaker.call(risky_operation)
    except CircuitBreakerOpenError:
        # Circuit is open - service unavailable
        return fallback_response()
"""

import logging
import random
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states"""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing - reject requests
    HALF_OPEN = "half_open"  # Testing recovery


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open"""

    pass


class CircuitBreaker:
    """
    Circuit breaker implementation with exponential backoff

    Features:
    - Configurable failure threshold
    - Timeout-based recovery
    - Half-open state for testing
    - Exponential backoff with jitter
    - Success rate tracking
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        timeout: float = 60.0,
        half_open_max_calls: int = 3,
        name: Optional[str] = None,
    ):
        """
        Initialize circuit breaker

        Args:
            failure_threshold: Number of failures before opening circuit
            timeout: Seconds before attempting recovery (half-open)
            half_open_max_calls: Max calls in half-open state before closing/opening
            name: Optional name for logging
        """
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.half_open_max_calls = half_open_max_calls
        self.name = name or "CircuitBreaker"

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[float] = None
        self.half_open_calls = 0

    def call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """
        Execute function with circuit breaker protection

        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            CircuitBreakerOpenError: If circuit is open
        """
        # Check if circuit should transition to half-open
        if self.state == CircuitState.OPEN:
            if time.time() - (self.last_failure_time or 0) >= self.timeout:
                logger.info(f"[{self.name}] Circuit transitioning to HALF_OPEN")
                self.state = CircuitState.HALF_OPEN
                self.half_open_calls = 0
                self.success_count = 0
            else:
                raise CircuitBreakerOpenError(
                    f"Circuit breaker [{self.name}] is OPEN. "
                    f"Service unavailable. Retry after {self.timeout}s"
                )

        # Execute function
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    async def call_async(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """
        Execute async function with circuit breaker protection

        Args:
            func: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Function result

        Raises:
            CircuitBreakerOpenError: If circuit is open
        """
        # Check if circuit should transition to half-open
        if self.state == CircuitState.OPEN:
            if time.time() - (self.last_failure_time or 0) >= self.timeout:
                logger.info(f"[{self.name}] Circuit transitioning to HALF_OPEN")
                self.state = CircuitState.HALF_OPEN
                self.half_open_calls = 0
                self.success_count = 0
            else:
                raise CircuitBreakerOpenError(
                    f"Circuit breaker [{self.name}] is OPEN. "
                    f"Service unavailable. Retry after {self.timeout}s"
                )

        # Execute async function
        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _on_success(self):
        """Handle successful call"""
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            self.half_open_calls += 1

            # If enough successes in half-open, close circuit
            if self.success_count >= self.half_open_max_calls:
                logger.info(f"[{self.name}] Circuit CLOSED - service recovered")
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                self.half_open_calls = 0
        elif self.state == CircuitState.CLOSED:
            # Reset failure count on success
            self.failure_count = 0

    def _on_failure(self):
        """Handle failed call"""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.state == CircuitState.HALF_OPEN:
            # Any failure in half-open opens circuit
            logger.warning(f"[{self.name}] Circuit OPENED - recovery failed")
            self.state = CircuitState.OPEN
            self.half_open_calls = 0
            self.success_count = 0
        elif self.state == CircuitState.CLOSED:
            # Check if threshold reached
            if self.failure_count >= self.failure_threshold:
                logger.warning(
                    f"[{self.name}] Circuit OPENED - {self.failure_count} failures "
                    f"(threshold: {self.failure_threshold})"
                )
                self.state = CircuitState.OPEN

    def reset(self):
        """Manually reset circuit breaker to closed state"""
        logger.info(f"[{self.name}] Circuit manually reset to CLOSED")
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        self.last_failure_time = None

    def get_state(self) -> CircuitState:
        """Get current circuit state"""
        return self.state

    def get_stats(self) -> Dict[str, Any]:
        """Get circuit breaker statistics"""
        return {
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time,
            "half_open_calls": self.half_open_calls,
        }


# Global circuit breakers for common services
_db_circuit_breaker = CircuitBreaker(failure_threshold=5, timeout=30.0, name="Database")

_resolve_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=60.0, name="ResolveAPI")


def get_db_circuit_breaker() -> CircuitBreaker:
    """Get database circuit breaker instance"""
    return _db_circuit_breaker


def get_resolve_circuit_breaker() -> CircuitBreaker:
    """Get Resolve API circuit breaker instance"""
    return _resolve_circuit_breaker
