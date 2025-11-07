#!/usr/bin/env python3
"""
Environment Variable Validation Script
Validates required environment variables before application startup

CRITICAL FIX: Ensures production deployments have all required configuration
"""

import os
import sys
from typing import List, Tuple


def validate_environment() -> Tuple[bool, List[str]]:
    """
    Validate environment variables for production readiness

    Returns:
        (is_valid, list_of_errors)
    """
    errors = []
    env = os.getenv("AUTORESOLVE_ENV", os.getenv("ENVIRONMENT", "dev")).lower()
    is_production = env in {"prod", "production"}

    # Required in production
    if is_production:
        required_vars = {
            "API_KEY": "API authentication key",
            "JWT_SECRET": "JWT token signing secret",
        }

        for var_name, description in required_vars.items():
            value = os.getenv(var_name)
            if not value:
                errors.append(f"Missing required environment variable: {var_name} ({description})")
            elif var_name == "JWT_SECRET" and len(value) < 32:
                errors.append(f"JWT_SECRET must be at least 32 characters for production")
            elif var_name == "API_KEY" and len(value) < 16:
                errors.append(f"API_KEY must be at least 16 characters for production")

        # Check DATABASE_URL in production
        if not os.getenv("DATABASE_URL"):
            errors.append("DATABASE_URL required in production environment")

    # Warn about insecure defaults in production
    if is_production:
        if os.getenv("ALLOWED_ORIGINS", "").strip() == "*":
            errors.append("ALLOWED_ORIGINS cannot be '*' in production")

        if os.getenv("PYTECTOR_STRICT", "true").lower() not in {"1", "true", "yes"}:
            errors.append("PYTECTOR_STRICT should be 'true' in production")

    return len(errors) == 0, errors


def main():
    """Main entry point for validation script"""
    is_valid, errors = validate_environment()

    if not is_valid:
        print("❌ Environment validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        print("\nFix these issues before starting the application.", file=sys.stderr)
        sys.exit(1)

    print("✅ Environment validation passed")
    sys.exit(0)


if __name__ == "__main__":
    main()
