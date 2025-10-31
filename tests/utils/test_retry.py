"""
Comprehensive tests for src/utils/retry.py
Target: 100% coverage
"""

import pytest
import time
from unittest.mock import Mock, patch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.retry import (
    CircuitBreaker,
    CircuitBreakerError,
    exponential_backoff_retry,
    timeout_retry,
    graceful_degradation,
)


class TestCircuitBreaker:
    """Test CircuitBreaker class"""

    def test_circuit_breaker_init(self):
        """Test circuit breaker initialization"""
        cb = CircuitBreaker(failure_threshold=5, recovery_timeout=60)
        assert cb.failure_threshold == 5
        assert cb.recovery_timeout == 60
        assert cb.failure_count == 0
        assert cb.last_failure_time is None
        assert cb.state == "CLOSED"

    def test_circuit_breaker_success(self):
        """Test circuit breaker with successful calls"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10)
        
        def successful_func():
            return "success"
        
        result = cb.call(successful_func)
        assert result == "success"
        assert cb.state == "CLOSED"
        assert cb.failure_count == 0

    def test_circuit_breaker_opens_after_threshold(self):
        """Test circuit breaker opens after threshold failures"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10)
        
        def failing_func():
            raise ValueError("Test failure")
        
        # Fail 3 times to reach threshold
        for i in range(3):
            with pytest.raises(ValueError):
                cb.call(failing_func)
        
        # Circuit should now be OPEN
        assert cb.state == "OPEN"
        assert cb.failure_count == 3

    def test_circuit_breaker_blocks_when_open(self):
        """Test circuit breaker blocks calls when open"""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10)
        
        def failing_func():
            raise ValueError("Test failure")
        
        # Trigger circuit to open
        for i in range(2):
            with pytest.raises(ValueError):
                cb.call(failing_func)
        
        # Next call should be blocked
        with pytest.raises(CircuitBreakerError):
            cb.call(failing_func)

    def test_circuit_breaker_half_open_after_timeout(self):
        """Test circuit breaker enters HALF_OPEN after recovery timeout"""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=1)
        
        def failing_func():
            raise ValueError("Test failure")
        
        # Open the circuit
        for i in range(2):
            with pytest.raises(ValueError):
                cb.call(failing_func)
        
        assert cb.state == "OPEN"
        
        # Wait for recovery timeout
        time.sleep(1.1)
        
        # Next call should attempt reset (HALF_OPEN)
        def successful_func():
            return "recovered"
        
        result = cb.call(successful_func)
        assert result == "recovered"
        assert cb.state == "CLOSED"
        assert cb.failure_count == 0

    def test_circuit_breaker_reopens_on_half_open_failure(self):
        """Test circuit breaker reopens if HALF_OPEN call fails"""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=1)
        
        def failing_func():
            raise ValueError("Failure")
        
        # Open circuit
        for i in range(2):
            with pytest.raises(ValueError):
                cb.call(failing_func)
        
        # Wait for recovery
        time.sleep(1.1)
        
        # Fail during HALF_OPEN
        with pytest.raises(ValueError):
            cb.call(failing_func)
        
        # Should reopen
        assert cb.state == "OPEN"


class TestExponentialBackoffRetry:
    """Test exponential backoff retry decorator"""

    def test_retry_succeeds_immediately(self):
        """Test function succeeds on first try"""
        call_count = 0
        
        @exponential_backoff_retry(max_retries=3, base_delay=0.1)
        def successful_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = successful_func()
        assert result == "success"
        assert call_count == 1

    def test_retry_succeeds_after_failures(self):
        """Test function succeeds after some failures"""
        call_count = 0
        
        @exponential_backoff_retry(max_retries=3, base_delay=0.01)
        def eventually_successful():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("Temporary failure")
            return "success"
        
        result = eventually_successful()
        assert result == "success"
        assert call_count == 3

    def test_retry_exhausts_retries(self):
        """Test function fails after exhausting retries"""
        @exponential_backoff_retry(max_retries=2, base_delay=0.01)
        def always_fails():
            raise ValueError("Permanent failure")
        
        with pytest.raises(ValueError, match="Permanent failure"):
            always_fails()

    def test_retry_specific_exceptions(self):
        """Test retry only on specific exceptions"""
        @exponential_backoff_retry(
            max_retries=2, 
            base_delay=0.01,
            exceptions=(ValueError,)
        )
        def raises_type_error():
            raise TypeError("Not retryable")
        
        # Should not retry TypeError
        with pytest.raises(TypeError):
            raises_type_error()

    def test_retry_exponential_delay(self):
        """Test that delays increase exponentially"""
        call_times = []
        
        @exponential_backoff_retry(max_retries=3, base_delay=0.1, jitter=False)
        def failing_func():
            call_times.append(time.time())
            raise ValueError("Failure")
        
        with pytest.raises(ValueError):
            failing_func()
        
        # Check delays between attempts
        assert len(call_times) == 4  # Initial + 3 retries
        
        # Delays should be approximately 0.1, 0.2, 0.4 seconds
        delay1 = call_times[1] - call_times[0]
        delay2 = call_times[2] - call_times[1]
        
        assert 0.08 < delay1 < 0.15  # ~0.1s with tolerance
        assert 0.15 < delay2 < 0.25  # ~0.2s with tolerance

    def test_retry_with_jitter(self):
        """Test retry with jitter adds randomness"""
        @exponential_backoff_retry(max_retries=1, base_delay=0.1, jitter=True)
        def failing_func():
            raise ValueError("Failure")
        
        # Should complete without error (jitter just adds randomness to delay)
        with pytest.raises(ValueError):
            failing_func()

    def test_retry_max_delay_cap(self):
        """Test that delay is capped at max_delay"""
        call_times = []
        
        @exponential_backoff_retry(
            max_retries=5,
            base_delay=1.0,
            max_delay=2.0,
            jitter=False
        )
        def failing_func():
            call_times.append(time.time())
            raise ValueError("Failure")
        
        with pytest.raises(ValueError):
            failing_func()
        
        # Later delays should not exceed max_delay (2.0s)
        if len(call_times) >= 4:
            delay3 = call_times[3] - call_times[2]
            assert delay3 <= 2.5  # Max delay + some tolerance


class TestTimeoutRetry:
    """Test timeout retry decorator"""

    @pytest.mark.skipif(sys.platform == "win32", reason="Signal not available on Windows")
    def test_timeout_success(self):
        """Test function completes before timeout"""
        @timeout_retry(timeout=2.0, retries=1)
        def quick_func():
            return "success"
        
        result = quick_func()
        assert result == "success"

    @pytest.mark.skipif(sys.platform == "win32", reason="Signal not available on Windows")
    def test_timeout_triggers(self):
        """Test timeout triggers for slow function"""
        @timeout_retry(timeout=0.5, retries=1)
        def slow_func():
            time.sleep(2.0)
            return "should not reach"
        
        with pytest.raises(TimeoutError):
            slow_func()


class TestGracefulDegradation:
    """Test graceful degradation decorator"""

    def test_graceful_degradation_success(self):
        """Test function succeeds normally"""
        @graceful_degradation(fallback_value="fallback")
        def successful_func():
            return "success"
        
        result = successful_func()
        assert result == "success"

    def test_graceful_degradation_fallback_value(self):
        """Test fallback value is returned on failure"""
        @graceful_degradation(fallback_value="fallback")
        def failing_func():
            raise ValueError("Failure")
        
        result = failing_func()
        assert result == "fallback"

    def test_graceful_degradation_fallback_func(self):
        """Test fallback function is called on failure"""
        def fallback_func():
            return "fallback_result"
        
        @graceful_degradation(fallback_func=fallback_func)
        def failing_func():
            raise ValueError("Failure")
        
        result = failing_func()
        assert result == "fallback_result"

    def test_graceful_degradation_fallback_func_args(self):
        """Test fallback function receives same args"""
        def fallback_func(x, y):
            return x + y
        
        @graceful_degradation(fallback_func=fallback_func)
        def failing_func(x, y):
            raise ValueError("Failure")
        
        result = failing_func(10, 20)
        assert result == 30

    def test_graceful_degradation_fallback_func_fails(self):
        """Test returns fallback_value if fallback_func also fails"""
        def failing_fallback():
            raise ValueError("Fallback failed too")
        
        @graceful_degradation(
            fallback_func=failing_fallback,
            fallback_value="ultimate_fallback"
        )
        def failing_func():
            raise ValueError("Primary failure")
        
        result = failing_func()
        assert result == "ultimate_fallback"

    def test_graceful_degradation_none_fallback(self):
        """Test None is returned when no fallback specified"""
        @graceful_degradation()
        def failing_func():
            raise ValueError("Failure")
        
        result = failing_func()
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
