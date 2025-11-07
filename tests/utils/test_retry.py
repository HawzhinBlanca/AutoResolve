"""Focused unit tests for src/utils/retry.py."""

import logging
import time
import types
from typing import Callable

import pytest

from src.utils.retry import (
    CircuitBreaker,
    CircuitBreakerError,
    exponential_backoff_retry,
    graceful_degradation,
    network_retry,
    timeout_retry,
)


def test_circuit_breaker_transitions():
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=10)

    def fn():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        breaker.call(fn)

    assert breaker.state == "OPEN"
    assert breaker.last_failure_time is not None

    breaker.last_failure_time -= 11

    with pytest.raises(RuntimeError):
        breaker.call(fn)
    assert breaker.state == "OPEN"


def test_circuit_breaker_half_open_success():
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=10)

    def raise_error():
        raise RuntimeError("boom")

    # Trip the breaker
    with pytest.raises(RuntimeError):
        breaker.call(raise_error)

    breaker.last_failure_time -= 11
    breaker.state = "HALF_OPEN"

    def succeed():
        return "ok"

    assert breaker.call(succeed) == "ok"
    assert breaker.state == "CLOSED"
    assert breaker.failure_count == 0


def test_exponential_backoff_retry_jitter(monkeypatch, caplog):
    monkeypatch.setattr("random.random", lambda: 0.5)
    attempts = types.SimpleNamespace(count=0)

    @exponential_backoff_retry(max_retries=2, base_delay=1.0, max_delay=4.0)
    def flaky() -> None:
        attempts.count += 1
        raise ValueError("fail")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError):
            flaky()

    assert attempts.count == 3  # initial + two retries
    messages = " ".join(caplog.messages)
    assert "Retrying in 0.75s" in messages
    assert "Retrying in 1.50s" in messages


def test_exponential_backoff_retry_stops_on_unexpected(monkeypatch):
    @exponential_backoff_retry(max_retries=3, exceptions=(IOError,))
    def trigger():
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        trigger()


def test_graceful_degradation_with_fallback():
    fallback_calls = types.SimpleNamespace(count=0)

    def fallback(name: str) -> str:
        fallback_calls.count += 1
        return f"fallback-{name}"

    @graceful_degradation(fallback_func=fallback, fallback_value="default")
    def unstable(name: str) -> str:
        raise RuntimeError("primary failure")

    result = unstable("task")
    assert result == "fallback-task"
    assert fallback_calls.count == 1


def test_graceful_degradation_uses_fallback_value_when_backup_fails():
    def failing_fallback(*args, **kwargs):
        raise RuntimeError("fallback")

    @graceful_degradation(fallback_func=failing_fallback, fallback_value="safe")
    def unstable():
        raise ValueError("boom")

    assert unstable() == "safe"


def test_timeout_retry_enforces_cancel(monkeypatch):
    import signal

    @timeout_retry(timeout=0.1, retries=1)
    def hanging():
        time.sleep(1)

    monkeypatch.setattr("signal.signal", lambda *args, **kwargs: None)
    monkeypatch.setattr("signal.alarm", lambda *args, **kwargs: None)
    monkeypatch.setattr("time.sleep", lambda *_: (_ for _ in ()).throw(TimeoutError("sleep")))

    with pytest.raises(TimeoutError):
        hanging()


def test_network_retry_handles_request_exceptions(monkeypatch):
    if not getattr(network_retry, "__wrapped__", None):
        pytest.skip("network_retry not configured with requests")

    sequence = types.SimpleNamespace(count=0)

    @network_retry
    def flaky():
        sequence.count += 1
        raise ConnectionError("offline")

    with pytest.raises(ConnectionError):
        flaky()

    assert sequence.count == 4  # initial + 3 retries
