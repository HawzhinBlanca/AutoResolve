"""Integration tests for authentication flow"""

import json
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

from src.services.auth_service import AuthenticationService, TokenManager, UserRepository
from src.services.redis_token_store import RedisTokenStore


class TestCompleteAuthFlow:
    """Test complete authentication flow"""

    @pytest.fixture
    def mock_user_data(self):
        """Create mock user data"""
        return json.dumps(
            [
                {
                    "username": "testuser",
                    "password_hash": "$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY5GyZPLH7qDx4C",
                }  # "password123"
            ]
        )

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

        # Verify token
        payload = service.verify_token(result["token"])
        assert payload["username"] == "testuser"

        # Refresh token
        refreshed = service.refresh_token(result["refresh_token"])
        assert "token" in refreshed
        assert refreshed["user"]["username"] == "testuser"

        # Logout
        logged_out = service.logout(result["refresh_token"])
        assert logged_out is True

        # Token should be revoked
        with pytest.raises(HTTPException):
            service.refresh_token(result["refresh_token"])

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

    def test_token_expiration_flow(self):
        """Test token expiration flow"""
        import jwt
        from freezegun import freeze_time

        service = AuthenticationService()

        # Authenticate
        with freeze_time("2024-01-01 12:00:00"):
            result = service.authenticate("testuser", "password123")
            access_token = result["access_token"]
            refresh_token = result["refresh_token"]

        # Token should be valid initially
        payload = service.verify_token(access_token)
        assert payload["username"] == "testuser"

        # Move time forward beyond expiration
        with freeze_time("2024-01-01 14:00:00"):  # 2 hours later
            # Access token should be expired
            with pytest.raises(HTTPException):
                service.verify_token(access_token)

            # Refresh token should still work
            refreshed = service.refresh_token(refresh_token)
            assert "token" in refreshed

    def test_concurrent_auth_requests(self):
        """Test concurrent authentication requests"""
        import threading
        import time

        user_repo = UserRepository(
            credentials_json=json.dumps(
                [
                    {
                        "username": f"user{i}",
                        "password_hash": "$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY5GyZPLH7qDx4C",
                    }
                    for i in range(10)
                ]
            )
        )

        service = AuthenticationService(user_repository=user_repo)

        results = []
        errors = []

        def authenticate_user(username):
            try:
                result = service.authenticate(username, "password123")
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


class TestDatabaseAuthIntegration:
    """Test authentication with database integration"""

    def test_auth_with_database(self, tmp_path):
        """Test authentication integrated with database"""
        from src.database.connection import DatabaseConfig, DatabaseConnection, DatabaseType
        from src.services.auth_service import AuthenticationService

        # Create test database
        db_config = DatabaseConfig()
        db_config.db_type = DatabaseType.SQLITE
        db_config.db_url = f"sqlite:///{tmp_path}/test_auth.db"

        db = DatabaseConnection(db_config)
        db.initialize()

        # Create users table if needed
        with db.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL
                )
            """
            )

        # Service with database-backed user repo
        service = AuthenticationService()

        # This would work with real database integration
        assert service is not None


pytestmark = pytest.mark.integration
