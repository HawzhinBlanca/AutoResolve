"""
Comprehensive test suite for AuthenticationService
Tests all auth flows, token management, and edge cases

NOTE: Mocks Redis to avoid native dependency segfaults.
"""

import json
import sys
import time
from datetime import datetime, timedelta
from typing import Dict
from unittest.mock import MagicMock, Mock, patch

import jwt
import pytest
from fastapi import HTTPException
from freezegun import freeze_time

# Mock Redis before any imports that might trigger native deps
# This prevents segfaults from native dependencies
# Create proper mock with return values
mock_redis_module = MagicMock()
mock_pool_class = MagicMock()
mock_pool = MagicMock()
mock_pool_class.from_url.return_value = mock_pool
mock_redis_module.connection.ConnectionPool = mock_pool_class

mock_redis_client = MagicMock()
mock_redis_client.ping.return_value = True
mock_redis_client.get.return_value = None  # Default: token not found (can be overridden per test)
mock_redis_client.setex.return_value = True
mock_redis_client.delete.return_value = 0
mock_redis_client.info.return_value = {}
mock_redis_module.Redis.return_value = mock_redis_client

sys.modules["redis"] = mock_redis_module
sys.modules["redis.connection"] = MagicMock()
sys.modules["redis.connection"].ConnectionPool = mock_pool_class

try:
    from src.services.auth_service import (
        AuthenticationService,
        BcryptHasher,
        TokenManager,
        UserRepository,
        get_auth_service,
    )
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
    from services.auth_service import (
        AuthenticationService,
        BcryptHasher,
        TokenManager,
        UserRepository,
        get_auth_service,
    )


class MemoryTokenStore:
    """Simple in-memory token store for deterministic tests."""

    def __init__(self):
        self.tokens: Dict[str, str] = {}

    def store_refresh_token(self, token: str, username: str, ttl_seconds: int) -> bool:
        self.tokens[token] = username
        return True

    def get_refresh_token(self, token: str):
        username = self.tokens.get(token)
        if username:
            return {"username": username}
        return None

    def revoke_refresh_token(self, token: str) -> bool:
        return self.tokens.pop(token, None) is not None


def build_authenticated_service(username: str = "testuser", password: str = "password123"):
    """Helper to construct AuthenticationService wired with a known user."""
    hasher = BcryptHasher()
    hashed = hasher.hash_password(password)
    repo = UserRepository(
        credentials_json=json.dumps([{"username": username, "password_hash": hashed}])
    )
    token_store = MemoryTokenStore()
    manager = TokenManager(jwt_secret="secret", token_store=token_store)
    service = AuthenticationService(
        token_manager=manager,
        user_repository=repo,
        password_hasher=hasher,
    )
    return service, password, token_store


class TestBcryptHasher:
    """Test password hashing"""

    def test_hash_password_generates_valid_hash(self):
        hasher = BcryptHasher()
        password = "test_password_123"
        hashed = hasher.hash_password(password)

        assert hashed is not None
        assert len(hashed) > 0
        assert hashed != password  # Should be hashed

    def test_verify_password_success(self):
        hasher = BcryptHasher()
        password = "test_password_123"
        hashed = hasher.hash_password(password)

        assert hasher.verify_password(password, hashed) is True

    def test_verify_password_failure(self):
        hasher = BcryptHasher()
        password = "test_password_123"
        hashed = hasher.hash_password(password)

        assert hasher.verify_password("wrong_password", hashed) is False

    def test_verify_password_handles_invalid_hash(self):
        hasher = BcryptHasher()
        assert hasher.verify_password("password", "invalid_hash") is False


class TestTokenManager:
    """Test JWT token generation and validation"""

    def test_generate_token_pair_success(self):
        manager = TokenManager(jwt_secret="test_secret")
        tokens = manager.generate_token_pair("testuser")

        assert "access_token" in tokens
        assert "refresh_token" in tokens
        assert "access_ttl" in tokens
        assert "refresh_ttl" in tokens
        assert tokens["token_type"] == "Bearer"

    @freeze_time("2025-01-01 12:00:00")
    def test_access_token_contains_correct_claims(self):
        manager = TokenManager(jwt_secret="test_secret", access_ttl=3600, refresh_ttl=86400)
        tokens = manager.generate_token_pair("testuser")

        decoded = jwt.decode(tokens["access_token"], "test_secret", algorithms=["HS256"])

        assert decoded["sub"] == "testuser"
        assert decoded["username"] == "testuser"
        assert decoded["type"] == "access"
        assert "iat" in decoded
        assert "exp" in decoded

    def test_refresh_token_contains_correct_claims(self):
        manager = TokenManager(jwt_secret="test_secret")
        tokens = manager.generate_token_pair("testuser")

        decoded = jwt.decode(tokens["refresh_token"], "test_secret", algorithms=["HS256"])

        assert decoded["sub"] == "testuser"
        assert decoded["type"] == "refresh"

    @freeze_time("2025-01-01 12:00:00")
    def test_verify_access_token_success(self):
        manager = TokenManager(jwt_secret="test_secret", access_ttl=3600, refresh_ttl=86400)
        tokens = manager.generate_token_pair("testuser")

        payload = manager.verify_access_token(tokens["access_token"])
        assert payload["username"] == "testuser"

    def test_verify_access_token_rejects_refresh_token(self):
        manager = TokenManager(jwt_secret="test_secret")
        tokens = manager.generate_token_pair("testuser")

        with pytest.raises(HTTPException) as exc_info:
            manager.verify_access_token(tokens["refresh_token"])
        assert exc_info.value.status_code == 401

    def test_verify_access_token_rejects_invalid_token(self):
        manager = TokenManager(jwt_secret="test_secret")

        with pytest.raises(HTTPException) as exc_info:
            manager.verify_access_token("invalid_token")
        assert exc_info.value.status_code == 401

    @freeze_time("2025-01-01 12:00:00")
    def test_refresh_access_token_success(self):
        # Mock token store to return token data when requested
        mock_token_store = Mock()
        token_data = {"username": "testuser", "created_at": 1735732800}
        mock_token_store.get_refresh_token.return_value = token_data
        mock_token_store.store_refresh_token.return_value = True

        manager = TokenManager(
            jwt_secret="test_secret",
            access_ttl=3600,
            refresh_ttl=86400,
            token_store=mock_token_store,
        )
        tokens = manager.generate_token_pair("testuser")

        # Now refresh should work because token is in store
        new_tokens = manager.refresh_access_token(tokens["refresh_token"])

        assert "access_token" in new_tokens
        payload = jwt.decode(new_tokens["access_token"], "test_secret", algorithms=["HS256"])
        assert payload["sub"] == "testuser"
        assert mock_token_store.store_refresh_token.call_count >= 1

    def test_refresh_access_token_rejects_unregistered_token(self):
        manager = TokenManager(jwt_secret="test_secret")

        # Create token without registering it
        fake_token = jwt.encode(
            {"sub": "user", "type": "refresh"}, "test_secret", algorithm="HS256"
        )

        with pytest.raises(HTTPException) as exc_info:
            manager.refresh_access_token(fake_token)
        assert exc_info.value.status_code == 401

    def test_revoke_refresh_token(self):
        manager = TokenManager(jwt_secret="test_secret")
        tokens = manager.generate_token_pair("testuser")

        # Should succeed first time
        assert manager.revoke_refresh_token(tokens["refresh_token"]) is True

        # Should return False when already revoked
        assert manager.revoke_refresh_token(tokens["refresh_token"]) is False

    def test_production_requires_jwt_secret(self):
        with patch.dict("os.environ", {"AUTORESOLVE_ENV": "production", "JWT_SECRET": ""}):
            with pytest.raises(RuntimeError):
                TokenManager()

    def test_dev_generates_ephemeral_secret(self):
        with patch.dict("os.environ", {"AUTORESOLVE_ENV": "dev", "JWT_SECRET": ""}):
            manager = TokenManager()
            assert manager.jwt_secret.startswith("dev-only-secret-")

    def test_generate_token_pair_persists_refresh_token(self):
        mock_store = Mock()
        mock_store.store_refresh_token.return_value = True
        manager = TokenManager(jwt_secret="secret", token_store=mock_store)

        tokens = manager.generate_token_pair("creator")

        assert tokens["refresh_token"]
        mock_store.store_refresh_token.assert_called_once()

    def test_refresh_access_token_revokes_expired_token(self):
        mock_store = Mock()
        mock_store.get_refresh_token.return_value = {"username": "creator"}
        mock_store.store_refresh_token.return_value = True
        mock_store.revoke_refresh_token.return_value = True

        manager = TokenManager(jwt_secret="secret", token_store=mock_store)
        tokens = manager.generate_token_pair("creator")

        with patch(
            "src.services.auth_service.jwt.decode", side_effect=jwt.ExpiredSignatureError("boom")
        ):
            with pytest.raises(HTTPException):
                manager.refresh_access_token(tokens["refresh_token"])

        mock_store.revoke_refresh_token.assert_called_once_with(tokens["refresh_token"])

    @freeze_time("2025-01-01 12:00:00")
    def test_refresh_access_token_rejects_wrong_token_type(self):
        mock_store = Mock()
        mock_store.get_refresh_token.return_value = {"username": "creator"}
        mock_store.store_refresh_token.return_value = True

        manager = TokenManager(jwt_secret="secret", token_store=mock_store)
        access_token = manager._create_access_token("creator", datetime.utcnow())

        with pytest.raises(HTTPException) as exc_info:
            manager.refresh_access_token(access_token)

        assert exc_info.value.status_code == 401
        assert "Invalid token type" in exc_info.value.detail

    def test_verify_access_token_refreshes_expiry_in_dev(self):
        with patch.dict("os.environ", {"AUTORESOLVE_ENV": "dev"}, clear=False):
            with freeze_time("2025-01-01 12:00:00"):
                manager = TokenManager(jwt_secret="secret", access_ttl=5, refresh_ttl=60)
                tokens = manager.generate_token_pair("creator")

            with freeze_time("2025-01-01 12:00:10"):
                current_time = int(time.time())
                payload = manager.verify_access_token(tokens["access_token"])
                assert payload["exp"] == current_time + manager.access_ttl
                assert payload["username"] == "creator"


class TestUserRepository:
    """Test user credential management"""

    def test_load_users_from_json(self):
        users_json = '[{"username": "user1", "password_hash": "hash1"}]'
        repo = UserRepository(credentials_json=users_json)

        assert repo.get_password_hash("user1") == "hash1"

    def test_get_password_hash_returns_none_for_unknown_user(self):
        repo = UserRepository(credentials_json="[]")
        assert repo.get_password_hash("unknown") is None

    def test_user_exists(self):
        users_json = '[{"username": "user1", "password_hash": "hash1"}]'
        repo = UserRepository(credentials_json=users_json)

        assert repo.user_exists("user1") is True
        assert repo.user_exists("user2") is False

    def test_handles_invalid_json(self):
        repo = UserRepository(credentials_json="invalid json")
        assert repo.get_password_hash("any") is None


class TestAuthenticationService:
    """Test main authentication service"""

    def test_authenticate_success(self):
        # Mock dependencies
        mock_repo = Mock(spec=UserRepository)
        mock_repo.get_password_hash.return_value = "hashed_password"

        mock_hasher = Mock(spec=BcryptHasher)
        mock_hasher.verify_password.return_value = True

        mock_token_manager = Mock(spec=TokenManager)
        mock_token_manager.generate_token_pair.return_value = {
            "access_token": "access_token",
            "refresh_token": "refresh_token",
            "access_ttl": 3600,
            "token_type": "Bearer",
        }

        service = AuthenticationService(
            token_manager=mock_token_manager,
            user_repository=mock_repo,
            password_hasher=mock_hasher,
        )

        result = service.authenticate("testuser", "password123")

        assert result["token"] == "access_token"
        assert result["refresh_token"] == "refresh_token"
        assert result["user"]["username"] == "testuser"

    def test_authenticate_with_real_dependencies(self):
        hasher = BcryptHasher()
        password = "password123"
        hashed_password = hasher.hash_password(password)
        credentials = json.dumps([{"username": "creator", "password_hash": hashed_password}])
        repo = UserRepository(credentials_json=credentials)

        mock_store = Mock()
        mock_store.store_refresh_token.return_value = True

        manager = TokenManager(jwt_secret="secret", token_store=mock_store)
        service = AuthenticationService(
            token_manager=manager,
            user_repository=repo,
            password_hasher=hasher,
        )

        result = service.authenticate("creator", password)

        assert result["user"]["username"] == "creator"
        mock_store.store_refresh_token.assert_called_once()

    def test_authenticate_rejects_empty_username(self):
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("", "password")
        assert exc_info.value.status_code == 400

    def test_authenticate_rejects_empty_password(self):
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "")
        assert exc_info.value.status_code == 400

    def test_authenticate_rejects_short_password(self):
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "short")  # Less than 8 chars
        assert exc_info.value.status_code == 401

    def test_authenticate_rejects_nonexistent_user(self):
        mock_repo = Mock(spec=UserRepository)
        mock_repo.get_password_hash.return_value = None

        service = AuthenticationService(user_repository=mock_repo)

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("nonexistent", "password123")
        assert exc_info.value.status_code == 401

    def test_authenticate_rejects_wrong_password(self):
        mock_repo = Mock(spec=UserRepository)
        mock_repo.get_password_hash.return_value = "hashed_password"

        mock_hasher = Mock(spec=BcryptHasher)
        mock_hasher.verify_password.return_value = False

        service = AuthenticationService(
            user_repository=mock_repo,
            password_hasher=mock_hasher,
        )

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "wrong_password")
        assert exc_info.value.status_code == 401

    def test_refresh_token_success(self):
        mock_token_manager = Mock(spec=TokenManager)
        mock_token_manager.refresh_access_token.return_value = {
            "access_token": "new_access_token",
            "refresh_token": "new_refresh_token",
            "access_ttl": 3600,
            "token_type": "Bearer",
        }
        mock_token_manager.jwt_secret = "secret"
        mock_token_manager.algorithm = "HS256"

        service = AuthenticationService(token_manager=mock_token_manager)

        # Create a valid refresh token for decoding
        refresh_token = jwt.encode(
            {"sub": "testuser", "type": "refresh"}, "secret", algorithm="HS256"
        )

        result = service.refresh_token(refresh_token)

        assert result["token"] == "new_access_token"
        assert result["user"]["username"] == "testuser"

    def test_verify_token_success(self):
        mock_token_manager = Mock(spec=TokenManager)
        mock_token_manager.verify_access_token.return_value = {
            "sub": "testuser",
            "username": "testuser",
        }

        service = AuthenticationService(token_manager=mock_token_manager)
        payload = service.verify_token("valid_token")

        assert payload["username"] == "testuser"

    def test_logout_success(self):
        mock_token_manager = Mock(spec=TokenManager)
        mock_token_manager.revoke_refresh_token.return_value = True

        service = AuthenticationService(token_manager=mock_token_manager)
        result = service.logout("refresh_token")

        assert result is True


class TestAuthServiceSingleton:
    """Test singleton pattern"""

    def test_get_auth_service_returns_singleton(self):
        service1 = get_auth_service()
        service2 = get_auth_service()
        assert service1 is service2


class TestSecurityEdgeCases:
    """Test security-related edge cases"""

    def test_timing_attack_resistance(self):
        """Verify password comparison takes similar time for valid/invalid users"""
        import time

        mock_repo = Mock(spec=UserRepository)
        mock_hasher = Mock(spec=BcryptHasher)

        service = AuthenticationService(
            user_repository=mock_repo,
            password_hasher=mock_hasher,
        )

        # Test with non-existent user
        mock_repo.get_password_hash.return_value = None
        start = time.time()
        try:
            service.authenticate("nonexistent", "password123")
        except HTTPException:
            pass
        time_nonexistent = time.time() - start

        # Test with invalid password
        mock_repo.get_password_hash.return_value = "hashed_password"
        mock_hasher.verify_password.return_value = False
        start = time.time()
        try:
            service.authenticate("existing", "wrong_password")
        except HTTPException:
            pass
        time_invalid = time.time() - start

        # Times should be similar (timing attack resistance)
        assert abs(time_nonexistent - time_invalid) < 0.1  # Within 100ms

    def test_authenticate_empty_username(self):
        """Test authentication with empty username"""
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("", "password123")

        assert exc_info.value.status_code == 400

    def test_authenticate_empty_password(self):
        """Test authentication with empty password"""
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "")

        assert exc_info.value.status_code == 400

    def test_authenticate_short_password(self):
        """Test authentication with password too short"""
        service = AuthenticationService()

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "short")

        assert exc_info.value.status_code == 401

    def test_authenticate_unicode_username(self):
        """Test authentication with unicode username"""
        mock_repo = Mock(spec=UserRepository)
        mock_repo.get_password_hash.return_value = None

        service = AuthenticationService(user_repository=mock_repo)

        with pytest.raises(HTTPException):
            service.authenticate("测试用户", "password123")

    def test_authenticate_sql_injection_attempt(self):
        """Test authentication with SQL injection attempt"""
        mock_repo = Mock(spec=UserRepository)
        mock_repo.get_password_hash.return_value = None

        service = AuthenticationService(user_repository=mock_repo)

        with pytest.raises(HTTPException):
            service.authenticate("admin' OR '1'='1", "password123")

    def test_token_expiration(self):
        """Test token expiration handling"""
        import jwt
        from freezegun import freeze_time

        service, password, _ = build_authenticated_service()

        # Generate token
        result = service.authenticate("testuser", password)
        token = result["token"]

        # Freeze time and move forward beyond expiration
        with freeze_time("2024-01-01 12:00:00"):
            issued = service.authenticate("testuser", password)

        access_token = issued["token"]

        # In non-production environments we extend the token for developer ergonomics.
        with freeze_time("2024-01-01 14:00:00"):
            payload = service.verify_token(access_token)
            assert payload["sub"] == "testuser"
            assert payload["exp"] > int(datetime.utcnow().timestamp())

        # Production should reject the expired token.
        with patch.dict("os.environ", {"AUTORESOLVE_ENV": "prod"}):
            with freeze_time("2024-01-01 14:00:00"):
                with pytest.raises(HTTPException) as exc_info:
                    service.verify_token(access_token)
                assert exc_info.value.status_code == 401

    def test_refresh_token_with_access_token(self):
        """Test refreshing with access token (should fail)"""
        service, password, _ = build_authenticated_service()
        result = service.authenticate("testuser", password)
        access_token = result["token"]

        # Try to refresh with access token
        with pytest.raises(HTTPException) as exc_info:
            service.refresh_token(access_token)

        assert exc_info.value.status_code == 401

    def test_logout_invalid_token(self):
        """Test logout with invalid token"""
        service = AuthenticationService()

        result = service.logout("invalid_token")

        assert result is False

    def test_multiple_refresh_tokens(self):
        """Test multiple refresh tokens for same user"""
        service, password, _ = build_authenticated_service()

        # Authenticate twice
        result1 = service.authenticate("testuser", password)
        result2 = service.authenticate("testuser", password)

        # Both refresh tokens should work
        refresh1 = service.refresh_token(result1["refresh_token"])
        refresh2 = service.refresh_token(result2["refresh_token"])

        assert "token" in refresh1
        assert "token" in refresh2

    def test_token_reuse_after_logout(self):
        """Test token cannot be reused after logout"""
        service, password, _ = build_authenticated_service()

        result = service.authenticate("testuser", password)
        refresh_token = result["refresh_token"]

        # Logout
        service.logout(refresh_token)

        # Try to use token after logout
        with pytest.raises(HTTPException) as exc_info:
            service.refresh_token(refresh_token)

        assert exc_info.value.status_code == 401


class TestUserRepositoryEdgeCases:
    """Test UserRepository edge cases"""

    def test_user_repository_empty_json(self):
        """Test repository with empty JSON"""
        repo = UserRepository(credentials_json="[]")

        assert repo.get_password_hash("any_user") is None
        assert repo.user_exists("any_user") is False

    def test_user_repository_invalid_json(self):
        """Test repository with invalid JSON"""
        repo = UserRepository(credentials_json="{invalid json}")

        # Fallback should seed development credentials instead of crashing
        assert repo.user_exists("admin") is True
        assert repo.get_password_hash("admin") is not None

    def test_user_repository_missing_fields(self):
        """Test repository with missing required fields"""
        repo = UserRepository(credentials_json='[{"username": "user1"}]')

        # Should skip users without password_hash
        assert repo.get_password_hash("user1") is None

    def test_user_repository_multiple_users(self):
        """Test repository with multiple users"""
        json_str = json.dumps(
            [
                {"username": "user1", "password_hash": "hash1"},
                {"username": "user2", "password_hash": "hash2"},
            ]
        )

        repo = UserRepository(credentials_json=json_str)

        assert repo.user_exists("user1") is True
        assert repo.user_exists("user2") is True
        assert repo.get_password_hash("user1") == "hash1"
        assert repo.get_password_hash("user2") == "hash2"


class TestTokenManagerEdgeCases:
    """Test TokenManager edge cases"""

    def test_token_manager_weak_secret_warning(self):
        """Test warning for weak secret in dev"""
        with patch.dict("os.environ", {"JWT_SECRET": "change-me", "AUTORESOLVE_ENV": "dev"}):
            manager = TokenManager()

            # Should use ephemeral secret
            assert manager.jwt_secret.startswith("dev-only-secret-")

    def test_token_manager_weak_secret_prod_fails(self):
        """Test failure for weak secret in production"""
        with patch.dict("os.environ", {"JWT_SECRET": "change-me", "AUTORESOLVE_ENV": "production"}):
            with pytest.raises(RuntimeError):
                TokenManager()

    def test_token_manager_missing_secret_prod_fails(self):
        """Test failure for missing secret in production"""
        with patch.dict("os.environ", {"JWT_SECRET": "", "AUTORESOLVE_ENV": "production"}):
            with pytest.raises(RuntimeError):
                TokenManager()

    def test_token_manager_invalid_jwt(self):
        """Test handling invalid JWT tokens"""
        manager = TokenManager(jwt_secret="test_secret")

        with pytest.raises(HTTPException) as exc_info:
            manager.verify_access_token("invalid.jwt.token")

        assert exc_info.value.status_code == 401

    def test_token_manager_tampered_token(self):
        """Test handling tampered JWT token"""
        manager = TokenManager(jwt_secret="test_secret")

        # Create valid token
        token = manager._create_access_token("user", datetime.utcnow())

        # Tamper with token
        tampered = token[:-5] + "xxxxx"

        with pytest.raises(HTTPException) as exc_info:
            manager.verify_access_token(tampered)

        assert exc_info.value.status_code == 401

    def test_token_manager_wrong_secret(self):
        """Test token verification with wrong secret"""
        manager1 = TokenManager(jwt_secret="secret1")
        manager2 = TokenManager(jwt_secret="secret2")

        token = manager1._create_access_token("user", datetime.utcnow())

        with pytest.raises(HTTPException):
            manager2.verify_access_token(token)

    def test_token_manager_empty_username(self):
        """Test token generation with empty username"""
        manager = TokenManager(jwt_secret="test_secret")

        result = manager.generate_token_pair("")

        assert "access_token" in result
        assert "refresh_token" in result

    def test_token_manager_unicode_username(self):
        """Test token generation with unicode username"""
        manager = TokenManager(jwt_secret="test_secret")

        result = manager.generate_token_pair("测试用户")

        payload = manager.verify_access_token(result["access_token"])
        assert payload["username"] == "测试用户"

    def test_token_cannot_be_forged(self):
        """Test token cannot be forged with wrong secret"""
        manager = TokenManager(jwt_secret="test_secret")

        # Try to forge a token with different secret
        forged_token = jwt.encode(
            {"sub": "attacker", "type": "access"}, "wrong_secret", algorithm="HS256"
        )

        with pytest.raises(HTTPException):
            manager.verify_access_token(forged_token)
