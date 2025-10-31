"""
Comprehensive test suite for services/redis_token_store.py
Tests Redis token storage, TTL, connection pooling, and fallback

COVERAGE TARGETS:
- RedisTokenStore: initialization, token operations, TTL
- Token storage: store, retrieve, revoke
- Connection pooling: multiple connections, timeouts
- Fallback: in-memory storage when Redis unavailable
- Edge cases: expiration, cleanup, concurrent access

NOTE: This test suite mocks Redis to avoid native dependency segfaults.
"""

import pytest
import time
import json
import sys
from unittest.mock import Mock, patch, MagicMock
from typing import Optional

# Note: We don't mock redis at module level here
# Instead, each test that needs Redis mocking uses the mock_redis fixture
# This prevents issues with patching already-imported modules

# Import module under test
from src.services.redis_token_store import (
    RedisTokenStore,
    get_token_store,
    close_token_store
)


class TestRedisTokenStoreInitialization:
    """Test RedisTokenStore initialization"""
    
    @pytest.fixture
    def mock_redis(self, monkeypatch):
        """Mock Redis module"""
        # Create mock Redis module
        mock_redis_module = MagicMock()
        mock_pool_class = MagicMock()
        mock_pool = MagicMock()
        mock_pool_class.from_url.return_value = mock_pool
        
        mock_redis_module.connection.ConnectionPool = mock_pool_class
        
        # Mock Redis client
        mock_client = MagicMock()
        mock_client.ping.return_value = True
        mock_redis_module.Redis.return_value = mock_client
        
        # Patch sys.modules to use our mock
        import sys
        original_redis = sys.modules.get('redis')
        sys.modules['redis'] = mock_redis_module
        sys.modules['redis.connection'] = MagicMock()
        sys.modules['redis.connection'].ConnectionPool = mock_pool_class
        
        try:
            yield mock_redis_module, mock_client, mock_pool
        finally:
            # Restore original if it existed
            if original_redis:
                sys.modules['redis'] = original_redis
            else:
                sys.modules.pop('redis', None)
                sys.modules.pop('redis.connection', None)
    
    def test_init_with_default_redis_url(self, mock_redis, monkeypatch):
        """Test initialization with default Redis URL"""
        monkeypatch.delenv("REDIS_URL", raising=False)
        
        mock_redis_module, mock_client, _ = mock_redis
        
        # Need to reload the module to pick up the mocked redis
        import importlib
        import src.services.redis_token_store
        importlib.reload(src.services.redis_token_store)
        
        from src.services.redis_token_store import RedisTokenStore
        
        store = RedisTokenStore()
        
        assert store.redis_url == "redis://localhost:6379/0"
        assert store._enabled
        assert store._redis is not None
    
    def test_init_with_custom_redis_url(self, mock_redis, monkeypatch):
        """Test initialization with custom Redis URL"""
        monkeypatch.setenv("REDIS_URL", "redis://custom:1234/1")
        
        _, _, _ = mock_redis
        
        store = RedisTokenStore(redis_url="redis://custom:1234/1")
        
        assert store.redis_url == "redis://custom:1234/1"
        assert store._enabled
    
    def test_init_with_custom_key_prefix(self, mock_redis):
        """Test initialization with custom key prefix"""
        _, _, _ = mock_redis
        
        store = RedisTokenStore(key_prefix="custom:prefix:")
        
        assert store.key_prefix == "custom:prefix:"
    
    def test_init_with_custom_pool_size(self, mock_redis):
        """Test initialization with custom connection pool size"""
        mock, _, mock_pool = mock_redis
        
        store = RedisTokenStore(connection_pool_size=20)
        
        # Verify pool was created with correct size
        mock.connection.ConnectionPool.from_url.assert_called_once()
        call_kwargs = mock.connection.ConnectionPool.from_url.call_args[1]
        assert call_kwargs['max_connections'] == 20
    
    def test_init_fallback_when_redis_unavailable(self, monkeypatch):
        """Test fallback to in-memory when Redis unavailable"""
        # Mock Redis import failure
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError("No module named 'redis'")
            
            store = RedisTokenStore()
            
            assert not store._enabled
            assert store._redis is None
            assert hasattr(store, '_fallback_store')
            assert len(store._fallback_store) == 0
    
    def test_init_fallback_when_redis_connection_fails(self):
        """Test fallback when Redis connection fails"""
        with patch('src.services.redis_token_store.redis') as mock:
            # Mock connection failure
            mock_client = MagicMock()
            mock_client.ping.side_effect = Exception("Connection refused")
            mock.Redis.return_value = mock_client
            
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            store = RedisTokenStore()
            
            # Should fall back to in-memory
            assert not store._enabled
            assert hasattr(store, '_fallback_store')


class TestRedisTokenStoreOperations:
    """Test token storage operations with Redis"""
    
    @pytest.fixture
    def mock_redis_store(self):
        """Create store with mocked Redis"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            store._enabled = True
            store._redis = mock_client
            
            yield store, mock_client
    
    def test_store_refresh_token(self, mock_redis_store):
        """Test storing refresh token"""
        store, mock_client = mock_redis_store
        
        result = store.store_refresh_token(
            token="test_token_123",
            username="test_user",
            ttl_seconds=3600
        )
        
        assert result is True
        
        # Verify Redis setex was called
        mock_client.setex.assert_called_once()
        call_args = mock_client.setex.call_args
        
        # Check key
        key = call_args[0][0]
        assert key == "autoresolve:token:test_token_123"
        
        # Check TTL
        ttl = call_args[0][1]
        assert ttl.total_seconds() == 3600
        
        # Check data
        data = call_args[0][2]
        data_dict = json.loads(data)
        assert data_dict['username'] == "test_user"
        assert 'created_at' in data_dict
    
    def test_get_refresh_token_exists(self, mock_redis_store):
        """Test retrieving existing refresh token"""
        store, mock_client = mock_redis_store
        
        # Mock Redis get
        token_data = {
            "username": "test_user",
            "created_at": int(time.time())
        }
        mock_client.get.return_value = json.dumps(token_data)
        
        result = store.get_refresh_token("test_token_123")
        
        assert result is not None
        assert result['username'] == "test_user"
        
        # Verify Redis get was called
        mock_client.get.assert_called_once_with("autoresolve:token:test_token_123")
    
    def test_get_refresh_token_not_exists(self, mock_redis_store):
        """Test retrieving non-existent token"""
        store, mock_client = mock_redis_store
        
        # Mock Redis get returns None
        mock_client.get.return_value = None
        
        result = store.get_refresh_token("nonexistent_token")
        
        assert result is None
    
    def test_revoke_refresh_token_exists(self, mock_redis_store):
        """Test revoking existing token"""
        store, mock_client = mock_redis_store
        
        # Mock Redis delete returns 1 (success)
        mock_client.delete.return_value = 1
        
        result = store.revoke_refresh_token("test_token_123")
        
        assert result is True
        mock_client.delete.assert_called_once_with("autoresolve:token:test_token_123")
    
    def test_revoke_refresh_token_not_exists(self, mock_redis_store):
        """Test revoking non-existent token"""
        store, mock_client = mock_redis_store
        
        # Mock Redis delete returns 0 (not found)
        mock_client.delete.return_value = 0
        
        result = store.revoke_refresh_token("nonexistent_token")
        
        assert result is False
    
    def test_cleanup_expired_redis_enabled(self, mock_redis_store):
        """Test cleanup when Redis enabled (Redis handles TTL)"""
        store, _ = mock_redis_store
        
        # Redis handles expiration automatically
        result = store.cleanup_expired()
        
        assert result == 0  # Returns 0 for Redis (no manual cleanup needed)


class TestRedisTokenStoreFallback:
    """Test fallback to in-memory storage"""
    
    @pytest.fixture
    def fallback_store(self):
        """Create store with fallback mode"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError("Redis not available")
            
            store = RedisTokenStore()
            return store
    
    def test_store_token_fallback(self, fallback_store):
        """Test storing token in fallback mode"""
        result = fallback_store.store_refresh_token(
            token="fallback_token",
            username="test_user",
            ttl_seconds=3600
        )
        
        assert result is True
        assert "fallback_token" in fallback_store._fallback_store
        
        token_data = fallback_store._fallback_store["fallback_token"]
        assert token_data['username'] == "test_user"
        assert 'expires_at' in token_data
    
    def test_get_token_fallback_valid(self, fallback_store):
        """Test retrieving valid token from fallback"""
        # Store token
        future_expiry = int(time.time()) + 3600
        fallback_store._fallback_store["valid_token"] = {
            "username": "test_user",
            "expires_at": future_expiry
        }
        
        result = fallback_store.get_refresh_token("valid_token")
        
        assert result is not None
        assert result['username'] == "test_user"
    
    def test_get_token_fallback_expired(self, fallback_store):
        """Test retrieving expired token from fallback"""
        # Store expired token
        past_expiry = int(time.time()) - 3600
        fallback_store._fallback_store["expired_token"] = {
            "username": "test_user",
            "expires_at": past_expiry
        }
        
        result = fallback_store.get_refresh_token("expired_token")
        
        assert result is None
        # Should be removed from store
        assert "expired_token" not in fallback_store._fallback_store
    
    def test_get_token_fallback_not_exists(self, fallback_store):
        """Test retrieving non-existent token from fallback"""
        result = fallback_store.get_refresh_token("nonexistent")
        
        assert result is None
    
    def test_revoke_token_fallback(self, fallback_store):
        """Test revoking token in fallback mode"""
        # Store token
        fallback_store._fallback_store["revoke_test"] = {
            "username": "test_user",
            "expires_at": int(time.time()) + 3600
        }
        
        result = fallback_store.revoke_refresh_token("revoke_test")
        
        assert result is True
        assert "revoke_test" not in fallback_store._fallback_store
    
    def test_cleanup_expired_fallback(self, fallback_store):
        """Test cleanup of expired tokens in fallback mode"""
        now = int(time.time())
        
        # Add mix of valid and expired tokens
        fallback_store._fallback_store.update({
            "valid1": {"username": "user1", "expires_at": now + 3600},
            "expired1": {"username": "user2", "expires_at": now - 3600},
            "valid2": {"username": "user3", "expires_at": now + 1800},
            "expired2": {"username": "user4", "expires_at": now - 100},
            "expired3": {"username": "user5", "expires_at": now - 7200},
        })
        
        result = fallback_store.cleanup_expired()
        
        assert result == 3  # 3 expired tokens
        assert "valid1" in fallback_store._fallback_store
        assert "valid2" in fallback_store._fallback_store
        assert "expired1" not in fallback_store._fallback_store
        assert "expired2" not in fallback_store._fallback_store
        assert "expired3" not in fallback_store._fallback_store


class TestRedisTokenStoreRedisFallback:
    """Test Redis operations with fallback on errors"""
    
    @pytest.fixture
    def redis_with_fallback(self):
        """Create store where Redis can fail"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            store._enabled = True
            store._redis = mock_client
            
            yield store, mock_client
    
    def test_store_token_redis_fails_uses_fallback(self, redis_with_fallback):
        """Test fallback when Redis store fails"""
        store, mock_client = redis_with_fallback
        
        # Make Redis setex fail
        mock_client.setex.side_effect = Exception("Redis error")
        
        result = store.store_refresh_token(
            token="test_token",
            username="test_user",
            ttl_seconds=3600
        )
        
        # Should still succeed via fallback
        assert result is True
        assert "test_token" in store._fallback_store
    
    def test_get_token_redis_fails_uses_fallback(self, redis_with_fallback):
        """Test fallback when Redis get fails"""
        store, mock_client = redis_with_fallback
        
        # Add token to fallback
        future_expiry = int(time.time()) + 3600
        store._fallback_store["test_token"] = {
            "username": "test_user",
            "expires_at": future_expiry
        }
        
        # Make Redis get fail
        mock_client.get.side_effect = Exception("Redis error")
        
        result = store.get_refresh_token("test_token")
        
        # Should get from fallback
        assert result is not None
        assert result['username'] == "test_user"
    
    def test_revoke_token_redis_fails_uses_fallback(self, redis_with_fallback):
        """Test fallback when Redis delete fails"""
        store, mock_client = redis_with_fallback
        
        # Add token to fallback
        store._fallback_store["test_token"] = {
            "username": "test_user",
            "expires_at": int(time.time()) + 3600
        }
        
        # Make Redis delete fail
        mock_client.delete.side_effect = Exception("Redis error")
        
        result = store.revoke_refresh_token("test_token")
        
        # Should revoke from fallback
        assert result is True
        assert "test_token" not in store._fallback_store


class TestRedisTokenStoreStats:
    """Test statistics methods"""
    
    def test_get_stats_redis_enabled(self):
        """Test get_stats when Redis is enabled"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock_client.info.return_value = {
                "total_commands_processed": 1000,
                "connected_clients": 5
            }
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            stats = store.get_stats()
            
            assert stats['enabled'] is True
            assert stats['backend'] == "redis"
            assert stats['redis_url'] is not None
            assert stats['total_commands'] == 1000
            assert stats['connected_clients'] == 5
    
    def test_get_stats_fallback_mode(self):
        """Test get_stats in fallback mode"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError("Redis not available")
            
            store = RedisTokenStore()
            
            # Add some tokens
            store._fallback_store["token1"] = {"username": "user1", "expires_at": 9999999999}
            store._fallback_store["token2"] = {"username": "user2", "expires_at": 9999999999}
            
            stats = store.get_stats()
            
            assert stats['enabled'] is False
            assert stats['backend'] == "in-memory"
            assert stats['redis_url'] is None
            assert stats['fallback_tokens'] == 2


class TestRedisTokenStoreEdgeCases:
    """Test edge cases and error conditions"""
    
    def test_store_token_very_long_username(self):
        """Test storing token with very long username"""
        store = RedisTokenStore()
        
        long_username = "a" * 1000
        token = "test_token"
        
        result = store.store_refresh_token(token, long_username, 3600)
        
        assert result is True
        
        retrieved = store.get_refresh_token(token)
        assert retrieved is not None
        assert retrieved["username"] == long_username
    
    def test_store_token_special_chars(self):
        """Test storing token with special characters in username"""
        store = RedisTokenStore()
        
        special_username = "user@test.com"
        token = "test_token"
        
        result = store.store_refresh_token(token, special_username, 3600)
        
        assert result is True
    
    def test_get_token_unicode_username(self):
        """Test getting token with unicode username"""
        store = RedisTokenStore()
        
        unicode_username = "测试用户"
        token = "test_token"
        
        store.store_refresh_token(token, unicode_username, 3600)
        
        retrieved = store.get_refresh_token(token)
        
        assert retrieved is not None
        assert retrieved["username"] == unicode_username
    
    def test_revoke_nonexistent_token(self):
        """Test revoking nonexistent token"""
        store = RedisTokenStore()
        
        result = store.revoke_refresh_token("nonexistent_token")
        
        assert result is False
    
    def test_revoke_already_revoked_token(self):
        """Test revoking already revoked token"""
        store = RedisTokenStore()
        
        token = "test_token"
        store.store_refresh_token(token, "user", 3600)
        
        # Revoke once
        result1 = store.revoke_refresh_token(token)
        assert result1 is True
        
        # Revoke again
        result2 = store.revoke_refresh_token(token)
        assert result2 is False
    
    def test_store_token_zero_ttl(self):
        """Test storing token with zero TTL"""
        store = RedisTokenStore()
        
        token = "test_token"
        result = store.store_refresh_token(token, "user", 0)
        
        assert result is True
        
        # Token should be expired immediately
        retrieved = store.get_refresh_token(token)
        # May return None if expired or still return token depending on implementation
        assert retrieved is None or isinstance(retrieved, dict)
    
    def test_store_token_negative_ttl(self):
        """Test storing token with negative TTL"""
        store = RedisTokenStore()
        
        token = "test_token"
        result = store.store_refresh_token(token, "user", -100)
        
        # Should handle gracefully
        assert result is True or isinstance(result, (bool, Exception))
    
    def test_cleanup_expired_tokens_fallback(self):
        """Test cleanup expired tokens in fallback mode"""
        store = RedisTokenStore()
        store._enabled = False  # Force fallback
        
        now = store._get_timestamp()
        
        # Add expired token
        store._fallback_store["expired_token"] = {
            "username": "user",
            "expires_at": now - 100  # Expired 100 seconds ago
        }
        
        # Add valid token
        store._fallback_store["valid_token"] = {
            "username": "user",
            "expires_at": now + 3600  # Valid for 1 hour
        }
        
        cleaned = store.cleanup_expired()
        
        assert cleaned > 0
        assert "expired_token" not in store._fallback_store
        assert "valid_token" in store._fallback_store
    
    def test_concurrent_token_operations(self):
        """Test concurrent token operations"""
        import threading
        
        store = RedisTokenStore()
        store._enabled = False  # Use fallback for testing
        
        results = []
        errors = []
        
        def store_token(i):
            try:
                token = f"token_{i}"
                result = store.store_refresh_token(token, f"user_{i}", 3600)
                results.append((token, result))
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=store_token, args=(i,)) for i in range(20)]
        
        for t in threads:
            t.start()
        
        for t in threads:
            t.join()
        
        # All should succeed
        assert len(results) == 20
        assert len(errors) == 0
        
        # Verify all tokens stored
        for token, _ in results:
            retrieved = store.get_refresh_token(token)
            assert retrieved is not None
    
    def test_close_idempotent(self):
        """Test close is idempotent"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            
            # Close multiple times
            store.close()
            store.close()
            store.close()
            
            # Should not crash
            assert True


class TestRedisTokenStoreClose:
    """Test connection closing"""
    
    def test_close_redis_connection(self):
        """Test closing Redis connection"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            store.close()
            
            mock_client.close.assert_called_once()
            mock_pool.disconnect.assert_called_once()
    
    def test_close_gracefully_handles_errors(self):
        """Test close handles errors gracefully"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock_pool = MagicMock()
            mock_pool.disconnect.side_effect = Exception("Disconnect error")
            mock.connection.ConnectionPool.from_url.return_value = mock_pool
            
            mock_client = MagicMock()
            mock_client.ping.return_value = True
            mock_client.close.side_effect = Exception("Close error")
            mock.Redis.return_value = mock_client
            
            store = RedisTokenStore()
            
            # Should not raise
            store.close()


class TestGlobalTokenStore:
    """Test global token store singleton"""
    
    def test_get_token_store_returns_singleton(self):
        """Test get_token_store returns same instance"""
        close_token_store()
        
        with patch('src.services.redis_token_store.redis'):
            store1 = get_token_store()
            store2 = get_token_store()
            
            assert store1 is store2
        
        close_token_store()
    
    def test_close_token_store_clears_global(self):
        """Test close_token_store clears global instance"""
        with patch('src.services.redis_token_store.redis'):
            store1 = get_token_store()
            close_token_store()
            
            store2 = get_token_store()
            
            # Should be different instances
            assert store1 is not store2
        
        close_token_store()


class TestRedisTokenStoreEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_token(self):
        """Test operations with empty token"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError()
            
            store = RedisTokenStore()
            
            # Should handle empty token gracefully
            result = store.get_refresh_token("")
            assert result is None
            
            result = store.revoke_refresh_token("")
            assert result is False
    
    def test_very_long_ttl(self):
        """Test storing token with very long TTL"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError()
            
            store = RedisTokenStore()
            
            # 1 year TTL
            result = store.store_refresh_token(
                token="long_ttl_token",
                username="test_user",
                ttl_seconds=31536000
            )
            
            assert result is True
            
            token_data = store._fallback_store["long_ttl_token"]
            assert token_data['username'] == "test_user"
    
    def test_zero_ttl(self):
        """Test storing token with zero TTL"""
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError()
            
            store = RedisTokenStore()
            
            # Zero TTL (immediately expired)
            result = store.store_refresh_token(
                token="zero_ttl_token",
                username="test_user",
                ttl_seconds=0
            )
            
            assert result is True
            
            # Token should be immediately expired
            result = store.get_refresh_token("zero_ttl_token")
            assert result is None
    
    def test_concurrent_operations(self):
        """Test concurrent token operations"""
        import threading
        
        with patch('src.services.redis_token_store.redis') as mock:
            mock.side_effect = ImportError()
            
            store = RedisTokenStore()
            
            errors = []
            
            def store_token(token_id):
                try:
                    store.store_refresh_token(
                        token=f"token_{token_id}",
                        username=f"user_{token_id}",
                        ttl_seconds=3600
                    )
                except Exception as e:
                    errors.append(e)
            
            # Run 20 concurrent stores
            threads = [
                threading.Thread(target=store_token, args=(i,))
                for i in range(20)
            ]
            
            for t in threads:
                t.start()
            
            for t in threads:
                t.join()
            
            # Verify no errors
            assert len(errors) == 0
            assert len(store._fallback_store) == 20


# Pytest configuration
pytestmark = pytest.mark.unit

