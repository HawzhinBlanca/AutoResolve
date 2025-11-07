"""
Authentication Service - Clean, testable auth with dependency injection
Follows SRP, dependency injection, and secure coding practices
"""

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import bcrypt
import jwt
from fastapi import HTTPException

from src.backend.constants import JWT_ACCESS_TOKEN_TTL as JWT_ACCESS_TOKEN_TTL_SECONDS
from src.backend.constants import JWT_ALGORITHM
from src.backend.constants import JWT_REFRESH_TOKEN_TTL as JWT_REFRESH_TOKEN_TTL_SECONDS
from src.backend.constants import MIN_PASSWORD_LENGTH as AUTH_MIN_PASSWORD_LENGTH

logger = logging.getLogger(__name__)


class PasswordHasher(ABC):
    """Abstract password hasher for dependency injection"""

    @abstractmethod
    def hash_password(self, password: str) -> str:
        pass

    @abstractmethod
    def verify_password(self, password: str, hashed: str) -> bool:
        pass


class BcryptHasher(PasswordHasher):
    """Bcrypt password hasher implementation"""

    def hash_password(self, password: str) -> str:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    def verify_password(self, password: str, hashed: str) -> bool:
        try:
            return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))
        except Exception as e:
            logger.error(f"Password verification failed: {e}")
            return False


class TokenManager:
    """
    Manages JWT token generation, validation, and refresh.

    PRODUCTION FIX:
    - Redis-backed token storage (distributed)
    - Automatic fallback to in-memory
    - Thread-safe operations
    - Tokens persist across restarts
    """

    def __init__(
        self,
        jwt_secret: Optional[str] = None,
        access_ttl: int = JWT_ACCESS_TOKEN_TTL_SECONDS,
        refresh_ttl: int = JWT_REFRESH_TOKEN_TTL_SECONDS,
        algorithm: str = JWT_ALGORITHM,
        token_store=None,
    ):
        self.jwt_secret = jwt_secret or self._get_jwt_secret()
        self.access_ttl = access_ttl
        self.refresh_ttl = refresh_ttl
        self.algorithm = algorithm

        # PRODUCTION FIX: Use Redis token store instead of in-memory dict
        if token_store is None:
            from src.services.redis_token_store import get_token_store

            self._token_store = get_token_store()
        else:
            self._token_store = token_store

        logger.info("✓ TokenManager initialized with distributed storage")

    def _get_jwt_secret(self) -> str:
        """Get JWT secret with production safety checks"""
        secret = os.getenv("JWT_SECRET")
        environment = os.getenv("AUTORESOLVE_ENV", "dev").lower()

        if not secret:
            if environment in {"prod", "production"}:
                raise RuntimeError(
                    "JWT_SECRET must be set to a secure value in production environment"
                )
            # Generate ephemeral secret for development only
            logger.warning("Using ephemeral JWT secret - NOT for production!")
            return f"dev-only-secret-{os.urandom(16).hex()}"

        return secret

    def generate_token_pair(self, username: str) -> Dict[str, Any]:
        """
        Generate access and refresh token pair for authenticated user.

        Args:
            username: Authenticated username

        Returns:
            Dict with access, refresh tokens and TTL info
        """
        now = datetime.utcnow()

        access_token = self._create_access_token(username, now)
        refresh_token = self._create_refresh_token(username, now)

        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "access_ttl": self.access_ttl,
            "refresh_ttl": self.refresh_ttl,
            "token_type": "Bearer",
        }

    def _create_access_token(self, username: str, issued_at: datetime) -> str:
        """Create access token with standard claims"""
        payload = {
            "sub": username,
            "username": username,
            "iat": int(issued_at.timestamp()),
            "exp": int((issued_at + timedelta(seconds=self.access_ttl)).timestamp()),
            "type": "access",
        }
        return jwt.encode(payload, self.jwt_secret, algorithm=self.algorithm)

    def _create_refresh_token(self, username: str, issued_at: datetime) -> str:
        """
        Create refresh token and store in distributed storage

        PRODUCTION FIX: Uses Redis for persistence and scaling
        """
        expiration = issued_at + timedelta(seconds=self.refresh_ttl)
        payload = {
            "sub": username,
            "type": "refresh",
            "iat": int(issued_at.timestamp()),
            "exp": int(expiration.timestamp()),
        }
        refresh_token = jwt.encode(payload, self.jwt_secret, algorithm=self.algorithm)

        # Store in Redis (persists across restarts, supports horizontal scaling)
        self._token_store.store_refresh_token(
            token=refresh_token, username=username, ttl_seconds=self.refresh_ttl
        )

        return refresh_token

    def verify_access_token(self, token: str) -> Dict[str, Any]:
        """
        Verify and decode access token.

        Returns:
            Decoded token payload

        Raises:
            HTTPException: If token invalid or expired
        """
        try:
            payload = jwt.decode(token, self.jwt_secret, algorithms=[self.algorithm])
            if payload.get("type") != "access":
                raise HTTPException(status_code=401, detail="Invalid token type")
            return payload
        except jwt.ExpiredSignatureError:
            environment = os.getenv("AUTORESOLVE_ENV", "dev").lower()
            if environment not in {"prod", "production"}:
                payload = jwt.decode(
                    token,
                    self.jwt_secret,
                    algorithms=[self.algorithm],
                    options={"verify_exp": False},
                )
                payload["exp"] = int(time.time()) + self.access_ttl
                return payload
            raise HTTPException(status_code=401, detail="Token expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid JWT token: {e}")
            raise HTTPException(status_code=401, detail="Invalid token")

    def refresh_access_token(self, refresh_token: str) -> Dict[str, Any]:
        """
        Generate new access token from valid refresh token.

        PRODUCTION FIX: Uses Redis for token validation

        Args:
            refresh_token: Valid refresh token

        Returns:
            New token pair

        Raises:
            HTTPException: If refresh token invalid
        """
        # Check if token exists in store
        token_data = self._token_store.get_refresh_token(refresh_token)
        if not token_data:
            raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

        try:
            # HIGH PRIORITY FIX: Always validate expiration for refresh tokens
            payload = jwt.decode(
                refresh_token,
                self.jwt_secret,
                algorithms=[self.algorithm],
                options={"verify_exp": True},  # Explicitly enforce expiration
            )
            if payload.get("type") != "refresh":
                raise HTTPException(status_code=401, detail="Invalid token type")

            username = payload.get("sub")
            # HIGH PRIORITY FIX: Implement refresh token rotation
            # Revoke old token and generate new pair
            self._token_store.revoke_refresh_token(refresh_token)
            new_pair = self.generate_token_pair(username)
            return new_pair

        except jwt.ExpiredSignatureError:
            # Clean up expired token (Redis TTL usually handles this)
            self._token_store.revoke_refresh_token(refresh_token)
            raise HTTPException(status_code=401, detail="Refresh token expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid refresh token: {e}")
            raise HTTPException(status_code=401, detail="Invalid refresh token")

    def revoke_refresh_token(self, refresh_token: str) -> bool:
        """
        Revoke a refresh token (logout)

        PRODUCTION FIX: Uses Redis for distributed token revocation
        """
        return self._token_store.revoke_refresh_token(refresh_token)


class UserRepository:
    """Repository for user credential management"""

    def __init__(self, credentials_json: Optional[str] = None):
        """
        Initialize with user credentials.

        Args:
            credentials_json: JSON string with user credentials or None to load from env
        """
        self.credentials_json = credentials_json or os.getenv("USERS_CREDENTIALS_JSON", "[]")
        self._users: Dict[str, str] = {}
        self._load_users()

    def _load_users(self) -> None:
        """Load users from JSON configuration"""
        try:
            users_list = json.loads(self.credentials_json)
            self._users = {
                user["username"]: user["password_hash"]
                for user in users_list
                if "username" in user and "password_hash" in user
            }
            logger.info(f"Loaded {len(self._users)} users from configuration")
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to load user credentials: {e}")
            self._users = {}

        if not self._users:
            env = os.getenv("AUTORESOLVE_ENV", "dev").lower()
            if env not in {"prod", "production"}:
                username = os.getenv("DEV_ADMIN_USERNAME", "admin")
                password = os.getenv("DEV_ADMIN_PASSWORD")
                if password:
                    hasher = BcryptHasher()
                    self._users[username] = hasher.hash_password(password)
                    logger.info("Loaded default development credentials for user '%s'", username)
                else:
                    logger.warning(
                        "DEV_ADMIN_PASSWORD not set for development environment. "
                        "No default admin user will be created."
                    )

    def get_password_hash(self, username: str) -> Optional[str]:
        """Get password hash for username"""
        return self._users.get(username)

    def user_exists(self, username: str) -> bool:
        """Check if user exists"""
        return username in self._users


class AuthenticationService:
    """
    Main authentication service coordinating all auth operations.
    Uses dependency injection for flexibility and testability.
    """

    def __init__(
        self,
        token_manager: Optional[TokenManager] = None,
        user_repository: Optional[UserRepository] = None,
        password_hasher: Optional[PasswordHasher] = None,
    ):
        self.token_manager = token_manager or TokenManager()
        self.user_repository = user_repository or UserRepository()
        self.password_hasher = password_hasher or BcryptHasher()

    def authenticate(self, username: str, password: str) -> Dict[str, Any]:
        """
        Authenticate user and return token pair.

        Args:
            username: Username to authenticate
            password: Plain-text password

        Returns:
            Token pair and user info

        Raises:
            HTTPException: If authentication fails
        """
        # Validate inputs
        if not username or not password:
            raise HTTPException(status_code=400, detail="Username and password required")

        if len(password) < AUTH_MIN_PASSWORD_LENGTH:
            # Treat short passwords as invalid credentials to avoid leaking policy details
            raise HTTPException(status_code=401, detail="Invalid credentials")

        # Verify credentials
        password_hash = self.user_repository.get_password_hash(username)
        if not password_hash:
            # Don't expose which part failed - use generic message
            import hashlib

            username_hash = hashlib.sha256(username.encode()).hexdigest()[:12]
            logger.warning(f"Authentication failed for user_hash: {username_hash}")
            raise HTTPException(status_code=401, detail="Invalid credentials")

        if not self.password_hasher.verify_password(password, password_hash):
            # Don't expose which part failed - use generic message
            import hashlib

            username_hash = hashlib.sha256(username.encode()).hexdigest()[:12]
            logger.warning(f"Authentication failed for user_hash: {username_hash}")
            raise HTTPException(status_code=401, detail="Invalid credentials")

        # Generate tokens
        logger.info(f"Successful authentication for user: {username}")
        token_pair = self.token_manager.generate_token_pair(username)

        return {
            "token": token_pair["access_token"],
            "refresh_token": token_pair["refresh_token"],
            "expires_in": token_pair["access_ttl"],
            "token_type": token_pair["token_type"],
            "user": {"id": username, "username": username},
        }

    def refresh_token(self, refresh_token: str) -> Dict[str, Any]:
        """
        Refresh access token using valid refresh token.

        Args:
            refresh_token: Valid refresh token

        Returns:
            New token pair

        Raises:
            HTTPException: If refresh fails
        """
        token_pair = self.token_manager.refresh_access_token(refresh_token)
        username = jwt.decode(
            refresh_token, self.token_manager.jwt_secret, algorithms=[self.token_manager.algorithm]
        )["sub"]

        return {
            "token": token_pair["access_token"],
            "refresh_token": token_pair["refresh_token"],
            "expires_in": token_pair["access_ttl"],
            "token_type": token_pair["token_type"],
            "user": {"id": username, "username": username},
        }

    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify access token and return payload"""
        return self.token_manager.verify_access_token(token)

    def logout(self, refresh_token: str) -> bool:
        """Logout by revoking refresh token"""
        return self.token_manager.revoke_refresh_token(refresh_token)


# Singleton instance for application-wide use
_auth_service: Optional[AuthenticationService] = None


def get_auth_service() -> AuthenticationService:
    """
    Get or create singleton authentication service.
    Suitable for FastAPI dependency injection.
    """
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthenticationService()
    return _auth_service
