from typing import Tuple
import os
import secrets


def validate_production_env_vars(env: str) -> Tuple[bool, str]:
    """Validate critical environment variables for production.

    Returns (ok, message). Does not raise so callers can decide behavior.
    """
    if env not in {"prod", "production"}:
        return True, "not production"

    api_key = os.getenv("API_KEY")
    jwt_secret = os.getenv("JWT_SECRET")

    if not api_key or not jwt_secret:
        return False, "API_KEY and JWT_SECRET must be set in production"

    # Basic entropy/length checks
    if len(api_key) < 32:
        return False, "API_KEY must be at least 32 characters"
    if len(jwt_secret) < 48:
        return False, "JWT_SECRET must be at least 48 characters"

    # Avoid obvious defaults
    low_defaults = {"changeme", "default", "password", "admin"}
    if api_key.lower() in low_defaults or jwt_secret.lower() in low_defaults:
        return False, "Secrets must not be trivial values"

    return True, "ok"
