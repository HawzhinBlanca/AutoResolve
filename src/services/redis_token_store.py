"""
Redis Token Store - AutoResolve V5.0
Production-grade token storage with Redis

FEATURES:
- Distributed token storage
- Automatic expiration
- Horizontal scaling support
- Connection pooling
- Graceful degradation
"""

import json
import logging
import os
import re
from datetime import timedelta
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def sanitize_redis_url(url: str) -> str:
    """Remove password from Redis URL for logging"""
    return re.sub(r":([^@]+)@", ":***@", url)


class RedisTokenStore:
    """
    Redis-backed token storage for distributed authentication

    PRODUCTION FIX:
    - Tokens persist across restarts
    - Supports horizontal scaling
    - Automatic TTL management
    - Connection pooling
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        key_prefix: str = "autoresolve:token:",
        connection_pool_size: int = 10,
    ):
        """
        Initialize Redis token store

        Args:
            redis_url: Redis connection URL (redis://host:port/db)
            key_prefix: Prefix for all token keys
            connection_pool_size: Size of connection pool
        """
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.key_prefix = key_prefix
        self._redis = None
        self._pool = None
        self._connection_pool_size = connection_pool_size
        self._enabled = True

        # Try to initialize Redis
        try:
            self._initialize_redis()
            logger.info(f"✓ Redis token store initialized: {sanitize_redis_url(self.redis_url)}")
        except Exception as e:
            # PRODUCTION FIX: Fail hard in production if Redis unavailable
            environment = os.getenv("AUTORESOLVE_ENV", "dev").lower()
            if environment in {"prod", "production"}:
                logger.critical(f"Redis is REQUIRED in production but unavailable: {e}")
                raise RuntimeError(
                    f"Redis token store required in production environment. "
                    f"Ensure Redis is running and REDIS_URL is correctly configured. Error: {e}"
                )

            # Only allow fallback in development
            logger.warning(
                f"⚠️  Redis not available, falling back to in-memory storage (DEV ONLY): {e}"
            )
            self._enabled = False
            self._fallback_store: Dict[str, Dict[str, Any]] = {}

    def _initialize_redis(self):
        """Initialize Redis connection with pooling"""
        try:
            # Lazy import to avoid segfaults if redis is not properly installed
            import redis
            from redis.connection import ConnectionPool

            # Create connection pool
            self._pool = ConnectionPool.from_url(
                self.redis_url,
                max_connections=self._connection_pool_size,
                decode_responses=True,  # Auto-decode to strings
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
            )

            # Create Redis client
            self._redis = redis.Redis(connection_pool=self._pool)

            # Test connection
            self._redis.ping()

        except ImportError:
            raise RuntimeError("Redis not installed. Install with: pip install redis hiredis")
        except Exception as e:
            raise RuntimeError(f"Failed to connect to Redis: {e}")

    def store_refresh_token(self, token: str, username: str, ttl_seconds: int) -> bool:
        """
        Store refresh token with automatic expiration

        Args:
            token: The refresh token
            username: Username associated with token
            ttl_seconds: Time to live in seconds

        Returns:
            True if stored successfully
        """
        key = f"{self.key_prefix}{token}"
        data = json.dumps({"username": username, "created_at": self._get_timestamp()})

        if self._enabled and self._redis:
            try:
                # Set with automatic expiration
                self._redis.setex(key, timedelta(seconds=ttl_seconds), data)
                logger.debug(f"Stored refresh token for {username} (TTL: {ttl_seconds}s)")
                return True

            except Exception as e:
                logger.error(f"Failed to store token in Redis: {e}")
                # Fall back to in-memory
                self._fallback_store[token] = {
                    "username": username,
                    "expires_at": self._get_timestamp() + ttl_seconds,
                }
                return True
        else:
            # In-memory fallback
            self._fallback_store[token] = {
                "username": username,
                "expires_at": self._get_timestamp() + ttl_seconds,
            }
            return True

    def get_refresh_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        Get refresh token data if valid

        Args:
            token: The refresh token

        Returns:
            Token data dict or None if not found/expired
        """
        key = f"{self.key_prefix}{token}"

        if self._enabled and self._redis:
            try:
                data_str = self._redis.get(key)
                if data_str:
                    return json.loads(data_str)
                return None

            except Exception as e:
                logger.error(f"Failed to get token from Redis: {e}")
                # Fall back to in-memory
                return self._get_from_fallback(token)
        else:
            # In-memory fallback
            return self._get_from_fallback(token)

    def revoke_refresh_token(self, token: str) -> bool:
        """
        Revoke (delete) a refresh token

        Args:
            token: The refresh token to revoke

        Returns:
            True if revoked, False if not found
        """
        key = f"{self.key_prefix}{token}"

        if self._enabled and self._redis:
            try:
                deleted = self._redis.delete(key)
                if deleted:
                    logger.info(f"Revoked refresh token")
                    return True
                return False

            except Exception as e:
                logger.error(f"Failed to revoke token in Redis: {e}")
                # Fall back to in-memory
                return self._fallback_store.pop(token, None) is not None
        else:
            # In-memory fallback
            return self._fallback_store.pop(token, None) is not None

    def cleanup_expired(self) -> int:
        """
        Cleanup expired tokens (Redis does this automatically via TTL)
        This method is for the in-memory fallback only

        Returns:
            Number of tokens cleaned up
        """
        if not self._enabled:
            now = self._get_timestamp()
            expired = [
                token
                for token, data in self._fallback_store.items()
                if data.get("expires_at", 0) < now
            ]

            for token in expired:
                self._fallback_store.pop(token, None)

            if expired:
                logger.info(f"Cleaned up {len(expired)} expired tokens from fallback store")

            return len(expired)

        return 0  # Redis handles this automatically

    def _get_from_fallback(self, token: str) -> Optional[Dict[str, Any]]:
        """Get token from in-memory fallback store"""
        data = self._fallback_store.get(token)
        if data:
            # Check expiration
            if data.get("expires_at", 0) > self._get_timestamp():
                return {"username": data["username"]}
            else:
                # Expired - remove it
                self._fallback_store.pop(token, None)
        return None

    def _get_timestamp(self) -> int:
        """Get current timestamp"""
        import time

        return int(time.time())

    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics"""
        stats = {
            "enabled": self._enabled,
            "backend": "redis" if self._enabled else "in-memory",
            "redis_url": self.redis_url if self._enabled else None,
        }

        if self._enabled and self._redis:
            try:
                info = self._redis.info("stats")
                stats.update(
                    {
                        "total_commands": info.get("total_commands_processed", 0),
                        "connected_clients": info.get("connected_clients", 0),
                    }
                )
            except Exception:
                pass
        else:
            stats["fallback_tokens"] = len(self._fallback_store)

        return stats

    def close(self):
        """Close Redis connection"""
        if self._redis:
            try:
                self._redis.close()
            except Exception:
                pass

        if self._pool:
            try:
                self._pool.disconnect()
            except Exception:
                pass

        logger.info("✓ Redis token store closed")


# Global token store instance
_token_store: Optional[RedisTokenStore] = None


def get_token_store() -> RedisTokenStore:
    """
    Get or create global token store

    Returns singleton RedisTokenStore instance
    """
    global _token_store

    if _token_store is None:
        _token_store = RedisTokenStore()

    return _token_store


def close_token_store():
    """Close global token store"""
    global _token_store

    if _token_store:
        _token_store.close()
        _token_store = None
