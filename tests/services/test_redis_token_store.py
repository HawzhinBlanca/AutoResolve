"""Tests for src/services/redis_token_store.py."""

import sys
import time
from types import SimpleNamespace

import pytest

from src.services.redis_token_store import RedisTokenStore, sanitize_redis_url


def test_sanitize_redis_url_masks_credentials():
    masked = sanitize_redis_url("redis://user:password@localhost:6379/0")
    assert masked == "redis:***@localhost:6379/0"


def test_sanitize_redis_url_without_credentials_is_passthrough():
    original = "redis://localhost:6379/0"
    assert sanitize_redis_url(original) == original


@pytest.fixture
def fallback_store(monkeypatch):
    monkeypatch.setenv("AUTORESOLVE_ENV", "dev")

    def fake_init(self):
        raise RuntimeError("redis unavailable")

    monkeypatch.setattr(RedisTokenStore, "_initialize_redis", fake_init)
    store = RedisTokenStore(redis_url="redis://example")
    assert not store._enabled
    return store


def test_fallback_store_save_and_get(fallback_store, monkeypatch):
    monkeypatch.setattr(RedisTokenStore, "_get_timestamp", lambda self: int(time.time()))
    assert fallback_store.store_refresh_token("token", "alice", ttl_seconds=60)
    data = fallback_store.get_refresh_token("token")
    assert data == {"username": "alice"}


def test_fallback_cleanup_expired(fallback_store, monkeypatch):
    now = int(time.time())
    monkeypatch.setattr(RedisTokenStore, "_get_timestamp", lambda self: now)
    fallback_store._fallback_store = {
        "valid": {"username": "ok", "expires_at": now + 10},
        "old": {"username": "expired", "expires_at": now - 10},
    }

    removed = fallback_store.cleanup_expired()
    assert removed == 1
    assert "valid" in fallback_store._fallback_store
    assert "old" not in fallback_store._fallback_store


def test_fallback_stats_reports_tokens(fallback_store):
    fallback_store._fallback_store = {"token": {"username": "bob", "expires_at": 9999}}
    stats = fallback_store.get_stats()
    assert stats["backend"] == "in-memory"
    assert stats["fallback_tokens"] == 1
    assert stats["redis_url"] is None


class FakeRedisClient:
    def __init__(self):
        self.data = {}
        self.deleted = set()

    def setex(self, key, ttl, value):
        self.data[key] = (ttl, value)

    def get(self, key):
        entry = self.data.get(key)
        return entry[1] if entry else None

    def delete(self, key):
        return 1 if self.data.pop(key, None) else 0

    def info(self, _section):
        return {"total_commands_processed": 1, "connected_clients": 2}

    def close(self):
        pass


class FakePool:
    def disconnect(self):
        pass


@pytest.fixture
def redis_store(monkeypatch):
    monkeypatch.setenv("AUTORESOLVE_ENV", "dev")

    def fake_initialize(self):
        self._redis = FakeRedisClient()
        self._pool = FakePool()

    monkeypatch.setattr(RedisTokenStore, "_initialize_redis", fake_initialize)
    return RedisTokenStore(redis_url="redis://example")


def test_redis_store_token(redis_store):
    assert redis_store.store_refresh_token("token", "user", ttl_seconds=30)
    key = f"{redis_store.key_prefix}token"
    assert key in redis_store._redis.data


def test_redis_get_and_revoke(redis_store):
    redis_store.store_refresh_token("token", "user", ttl_seconds=30)
    assert redis_store.get_refresh_token("token")["username"] == "user"
    assert redis_store.revoke_refresh_token("token") is True
    assert redis_store.get_refresh_token("token") is None


def test_redis_stats_and_close(redis_store):
    stats = redis_store.get_stats()
    assert stats["backend"] == "redis"
    assert stats["total_commands"] == 1
    redis_store.close()  # should not raise


def test_prod_environment_requires_redis(monkeypatch):
    monkeypatch.setenv("AUTORESOLVE_ENV", "prod")

    def failing_initialize(self):
        raise RuntimeError("redis unavailable")

    monkeypatch.setattr(RedisTokenStore, "_initialize_redis", failing_initialize)

    with pytest.raises(RuntimeError, match="Redis token store required"):
        RedisTokenStore(redis_url="redis://secure-host")
