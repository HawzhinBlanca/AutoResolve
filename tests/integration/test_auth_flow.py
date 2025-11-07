"""Integration tests for authentication flow"""

import json
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

from src.services.auth_service import (
    AuthenticationService,
    BcryptHasher,
    TokenManager,
    UserRepository,
)
from src.services.redis_token_store import RedisTokenStore


@pytest.fixture
def password_hasher():
    """Create password hasher - module-level fixture"""
    return BcryptHasher()


class TestCompleteAuthFlow:
    """Test complete authentication flow"""

    @pytest.fixture
    def mock_user_data(self, password_hasher):
        """Create mock user data with properly hashed password"""
        test_password = "password123"
        password_hash = password_hasher.hash_password(test_password)
        return json.dumps([{"username": "testuser", "password_hash": password_hash}])

    def test_complete_login_flow(self, mock_user_data):
        """Test complete login flow"""
        user_repo = UserRepository(credentials_json=mock_user_data)

        # Mock token store
        mock_token_store = Mock(spec=RedisTokenStore)
        mock_token_store.store_refresh_token.return_value = True
        mock_token_store.get_refresh_token.return_value = {"username": "testuser"}
        mock_token_store.revoke_refresh_token.return_value = True

        token_manager = TokenManager(
            jwt_secret="test_secret_123456789012345678901234", token_store=mock_token_store
        )
        service = AuthenticationService(user_repository=user_repo, token_manager=token_manager)

        # Login
        result = service.authenticate("testuser", "password123")

        assert "token" in result
        assert "refresh_token" in result
        assert result["user"]["username"] == "testuser"
        assert result["expires_in"] > 0
        assert result["token_type"] == "Bearer"

    def test_auth_failure_flow(self, mock_user_data):
        """Test authentication failure flow"""
        user_repo = UserRepository(credentials_json=mock_user_data)
        service = AuthenticationService(user_repository=user_repo)

        # Wrong password
        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("testuser", "wrong_password")
        assert exc_info.value.status_code == 401

        # Nonexistent user
        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("nonexistent", "password123")
        assert exc_info.value.status_code == 401

    def test_token_properties(self, password_hasher):
        """Test token generation has correct properties"""
        # Create service with test credentials
        test_password = "password123"
        password_hash = password_hasher.hash_password(test_password)
        user_repo = UserRepository(
            credentials_json=json.dumps([{"username": "testuser", "password_hash": password_hash}])
        )

        # Create token manager with explicit secret
        token_manager = TokenManager(jwt_secret="test_secret_123456789012345678901234")
        service = AuthenticationService(user_repository=user_repo, token_manager=token_manager)

        # Authenticate and get tokens
        result = service.authenticate("testuser", "password123")
        access_token = result["token"]
        refresh_token = result["refresh_token"]

        # Verify tokens are JWTs (have 3 parts separated by dots)
        assert access_token.count(".") == 2
        assert refresh_token.count(".") == 2

        # Verify token payload can be extracted (basic JWT structure test)
        # Skip expiration check since test may take some time
        import jwt

        decoded = jwt.decode(
            access_token,
            "test_secret_123456789012345678901234",
            algorithms=["HS256"],
            options={"verify_exp": False},
        )
        assert decoded["username"] == "testuser"
        assert "type" in decoded
        assert decoded["type"] == "access"

    def test_concurrent_auth_requests(self, password_hasher):
        """Test concurrent authentication requests"""
        import threading

        # Create users with properly hashed passwords
        test_password = "password123"
        password_hash = password_hasher.hash_password(test_password)
        users = [{"username": f"user{i}", "password_hash": password_hash} for i in range(10)]

        user_repo = UserRepository(credentials_json=json.dumps(users))
        service = AuthenticationService(user_repository=user_repo)

        results = []
        errors = []

        def authenticate_user(username):
            try:
                result = service.authenticate(username, test_password)
                results.append(result)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=authenticate_user, args=(f"user{i}",)) for i in range(10)
        ]

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        # All should succeed
        assert len(results) == 10
        assert len(errors) == 0


class TestAuthEdgeCases:
    """Test authentication edge cases"""

    def test_auth_empty_password(self, password_hasher):
        """Test authentication with empty password"""
        user_repo = UserRepository(credentials_json=json.dumps([]))
        service = AuthenticationService(user_repository=user_repo)

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("user", "")
        assert exc_info.value.status_code == 400

    def test_auth_missing_username(self, password_hasher):
        """Test authentication with missing username"""
        user_repo = UserRepository(credentials_json=json.dumps([]))
        service = AuthenticationService(user_repository=user_repo)

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("", "password")
        assert exc_info.value.status_code == 400

    def test_auth_nonexistent_user(self, password_hasher):
        """Test authentication with nonexistent user"""
        test_password = "password123"
        password_hash = password_hasher.hash_password(test_password)
        user_repo = UserRepository(
            credentials_json=json.dumps([{"username": "testuser", "password_hash": password_hash}])
        )
        service = AuthenticationService(user_repository=user_repo)

        with pytest.raises(HTTPException) as exc_info:
            service.authenticate("nonexistent", test_password)
        assert exc_info.value.status_code == 401

    def test_auth_logout_and_token_revocation(self, password_hasher, mock_redis):
        """Test logout and token revocation"""
        test_password = "password123"
        password_hash = password_hasher.hash_password(test_password)
        user_repo = UserRepository(
            credentials_json=json.dumps([{"username": "testuser", "password_hash": password_hash}])
        )

        mock_token_store = Mock(spec=RedisTokenStore)
        mock_token_store.store_refresh_token.return_value = True
        mock_token_store.get_refresh_token.return_value = {"username": "testuser"}
        mock_token_store.revoke_refresh_token.return_value = True

        service = AuthenticationService(
            user_repository=user_repo,
            token_manager=TokenManager(
                jwt_secret="test_secret_123456789012345678901234", token_store=mock_token_store
            ),
        )

        # Login
        result = service.authenticate("testuser", test_password)
        refresh_token = result["refresh_token"]

        # Logout
        success = service.logout(refresh_token)
        assert success is True
        mock_token_store.revoke_refresh_token.assert_called_once()


pytestmark = pytest.mark.integration
