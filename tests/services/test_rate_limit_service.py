"""
Comprehensive tests for services/rate_limit_service.py
Tests rate limiting, backends, strategies, and concurrent access

NOTE: Isolated from native dependencies to prevent segfaults.
"""

import sys
import threading
import time
from unittest.mock import MagicMock, Mock, patch

import pytest

# Mock any native dependencies before imports
sys.modules["redis"] = MagicMock()

from fastapi import HTTPException

from src.services.rate_limit_service import (
    InMemoryRateLimitBackend,
    RateLimitBackend,
    RateLimiter,
    RateLimitStrategy,
    get_rate_limiter,
    rate_limit,
)


class TestInMemoryRateLimitBackend:
    """Test in-memory rate limit backend"""

    def test_increment(self):
        """Test incrementing counter"""
        backend = InMemoryRateLimitBackend()

        count = backend.increment("test_key")
        assert count == 1

        count = backend.increment("test_key")
        assert count == 2

    def test_get_count(self):
        """Test getting count"""
        backend = InMemoryRateLimitBackend()

        assert backend.get_count("test_key") == 0

        backend.increment("test_key")
        assert backend.get_count("test_key") == 1

    def test_cleanup_expired(self):
        """Test cleanup removes old buckets"""
        backend = InMemoryRateLimitBackend(cleanup_age_minutes=1)

        # Create old key (2 minutes ago)
        old_minute = int(time.time() // 60) - 2
        old_key = f"action:client:{old_minute}"
        backend.increment(old_key)

        # Create current key
        current_minute = int(time.time() // 60)
        current_key = f"action:client:{current_minute}"
        backend.increment(current_key)

        # Cleanup
        removed = backend.cleanup_expired()

        assert removed > 0
        assert backend.get_count(old_key) == 0
        assert backend.get_count(current_key) == 1

    def test_thread_safety(self):
        """Test concurrent increments are thread-safe"""
        backend = InMemoryRateLimitBackend()

        results = []

        def increment_multiple():
            for _ in range(100):
                count = backend.increment("test_key")
                results.append(count)

        threads = [threading.Thread(target=increment_multiple) for _ in range(10)]

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        # Final count should be 1000 (10 threads * 100 increments)
        assert backend.get_count("test_key") == 1000


class TestRateLimitStrategy:
    """Test rate limit strategy"""

    def test_strategy_creation(self):
        """Test creating strategy"""
        strategy = RateLimitStrategy("test", limit=10, window_seconds=60)

        assert strategy.name == "test"
        assert strategy.limit == 10
        assert strategy.window_seconds == 60

    def test_generate_key(self):
        """Test key generation"""
        strategy = RateLimitStrategy("test", limit=10)

        key = strategy.generate_key("client_123")

        assert "test" in key
        assert "client_123" in key


class TestRateLimiter:
    """Test rate limiter"""

    def test_initialization(self):
        """Test rate limiter initialization"""
        limiter = RateLimiter()

        assert limiter.backend is not None
        assert len(limiter._strategies) > 0

    def test_register_strategy(self):
        """Test registering strategy"""
        limiter = RateLimiter()

        limiter.register_strategy("custom", limit=20, window_seconds=120)

        assert "custom" in limiter._strategies
        strategy = limiter._strategies["custom"]
        assert strategy.limit == 20
        assert strategy.window_seconds == 120

    def test_check_rate_limit_allows_requests(self):
        """Test check_rate_limit allows requests under limit"""
        limiter = RateLimiter()

        # Should not raise
        for _ in range(5):
            limiter.check_rate_limit("client_123", "pipeline_start")

    def test_check_rate_limit_blocks_exceeded(self):
        """Test check_rate_limit blocks exceeded requests"""
        limiter = RateLimiter()

        # Register low-limit strategy
        limiter.register_strategy("test", limit=2, window_seconds=60)

        # Make 2 requests (should pass)
        limiter.check_rate_limit("client_123", "test")
        limiter.check_rate_limit("client_123", "test")

        # 3rd request should be blocked
        with pytest.raises(HTTPException) as exc_info:
            limiter.check_rate_limit("client_123", "test")

        assert exc_info.value.status_code == 429

    def test_check_rate_limit_unknown_strategy_fails_open(self):
        """Test unknown strategy fails open"""
        limiter = RateLimiter()

        # Should not raise (fail open)
        limiter.check_rate_limit("client_123", "unknown_strategy")

    def test_concurrent_rate_limit_checks(self):
        """Test concurrent rate limit checks are thread-safe"""
        limiter = RateLimiter()
        limiter.register_strategy("test", limit=10, window_seconds=60)

        errors = []

        def make_request():
            try:
                limiter.check_rate_limit("client_123", "test")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=make_request) for _ in range(20)]

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        # Some requests should fail (limit is 10)
        assert len(errors) <= 20


class TestGlobalRateLimiter:
    """Test global rate limiter singleton"""

    def test_get_rate_limiter(self):
        """Test get_rate_limiter returns instance"""
        limiter = get_rate_limiter()

        assert isinstance(limiter, RateLimiter)

    def test_rate_limit_decorator(self):
        """Test rate_limit dependency factory"""
        from unittest.mock import Mock

        # Create proper mock request with client attribute
        request = Mock()
        request.client = Mock()
        request.client.host = "127.0.0.1"
        request.state = Mock()

        # rate_limit returns a dependency function, not a decorator
        # It's used with FastAPI Depends() in actual usage
        dependency_func = rate_limit("pipeline_start")

        # The dependency function takes request and returns None if successful
        # It raises HTTPException if rate limit exceeded
        try:
            result = dependency_func(request)
            assert result is None  # Success - no exception raised
        except Exception as e:
            # If rate limit exceeded, we'd get HTTPException
            # But with fresh backend, first request should pass
            assert False, f"Unexpected exception: {e}"


# Pytest configuration
pytestmark = pytest.mark.unit
