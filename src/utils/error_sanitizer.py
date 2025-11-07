"""
Error Sanitization Utilities - AutoResolve Production Security

Prevents information disclosure through exception messages by:
- Masking internal file paths
- Hiding database schema details
- Removing stack traces
- Sanitizing library version info
- Providing safe generic messages for production

CRITICAL: All error responses must use these sanitizers in production.
"""

import os
import re
from typing import Any, Dict, Optional


class ErrorSanitizer:
    """
    Sanitizes exception messages to prevent information disclosure

    Usage:
        sanitizer = ErrorSanitizer()
        safe_message = sanitizer.sanitize(exception)
    """

    def __init__(self, include_details: bool = None):
        """
        Initialize error sanitizer

        Args:
            include_details: Override for detail inclusion.
                           If None, checks AUTORESOLVE_ENV (details in dev only)
        """
        if include_details is None:
            env = os.getenv("AUTORESOLVE_ENV", "dev").lower()
            self.include_details = env not in {"prod", "production"}
        else:
            self.include_details = include_details

        # Map exception types to safe user-facing messages
        self.safe_messages = {
            FileNotFoundError: "Resource not found",
            PermissionError: "Access denied",
            ValueError: "Invalid input provided",
            KeyError: "Required field missing",
            TypeError: "Invalid data type",
            AttributeError: "Invalid request format",
            IOError: "File operation failed",
            OSError: "System operation failed",
            ConnectionError: "Connection failed",
            TimeoutError: "Operation timed out",
            MemoryError: "Insufficient resources",
            ImportError: "System configuration error",
        }

        # Patterns to remove from error messages (even in dev)
        self.sensitive_patterns = [
            (r"/Users/[^/]+/", "/home/user/"),  # User home paths
            (r"/home/[^/]+/", "/home/user/"),
            (r"/opt/[^/]+/", "/opt/app/"),
            (r"/var/[^/]+/", "/var/app/"),
            (r'password["\']?\s*[:=]\s*["\']?[^"\'\s]+', "password=***"),  # Passwords
            (r'api[_-]?key["\']?\s*[:=]\s*["\']?[^"\'\s]+', "api_key=***"),  # API keys
            (r'secret["\']?\s*[:=]\s*["\']?[^"\'\s]+', "secret=***"),  # Secrets
            (r'token["\']?\s*[:=]\s*["\']?[^"\'\s]+', "token=***"),  # Tokens
        ]

    def sanitize(self, error: Exception, context: Optional[str] = None) -> str:
        """
        Sanitize exception message for safe display to users

        Args:
            error: The exception to sanitize
            context: Optional context string (e.g., "upload", "export")

        Returns:
            Safe error message string
        """
        # Development mode: return detailed but sanitized message
        if self.include_details:
            return self._sanitize_detailed(error, context)

        # Production mode: return generic safe message
        return self._get_safe_message(error, context)

    def _get_safe_message(self, error: Exception, context: Optional[str] = None) -> str:
        """Get safe generic message for production"""
        # Check if we have a predefined safe message for this exception type
        error_type = type(error)

        # Try exact match first
        if error_type in self.safe_messages:
            base_message = self.safe_messages[error_type]
        else:
            # Try parent classes
            for exception_class, message in self.safe_messages.items():
                if isinstance(error, exception_class):
                    base_message = message
                    break
            else:
                # Default fallback
                base_message = "An error occurred"

        # Add context if provided
        if context:
            return f"{base_message} during {context}"

        return base_message

    def _sanitize_detailed(self, error: Exception, context: Optional[str] = None) -> str:
        """Sanitize but keep useful details for development"""
        message = str(error)

        # Remove sensitive information even in dev mode
        for pattern, replacement in self.sensitive_patterns:
            message = re.sub(pattern, replacement, message, flags=re.IGNORECASE)

        # Truncate very long messages
        if len(message) > 500:
            message = message[:497] + "..."

        # Add context if provided
        if context:
            return f"{context.capitalize()} error: {message}"

        return message

    def sanitize_dict(self, error_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize error dictionary (useful for JSON responses)

        Args:
            error_dict: Dictionary containing error information

        Returns:
            Sanitized dictionary safe for client response
        """
        sanitized = {}

        for key, value in error_dict.items():
            if key in {"password", "secret", "token", "api_key", "credential"}:
                sanitized[key] = "***"
            elif isinstance(value, str):
                # Sanitize string values
                sanitized_value = value
                for pattern, replacement in self.sensitive_patterns:
                    sanitized_value = re.sub(
                        pattern, replacement, sanitized_value, flags=re.IGNORECASE
                    )
                sanitized[key] = sanitized_value
            elif isinstance(value, dict):
                # Recursively sanitize nested dicts
                sanitized[key] = self.sanitize_dict(value)
            else:
                sanitized[key] = value

        return sanitized


# Global sanitizer instance
_sanitizer: Optional[ErrorSanitizer] = None


def get_sanitizer() -> ErrorSanitizer:
    """Get or create global error sanitizer instance"""
    global _sanitizer
    if _sanitizer is None:
        _sanitizer = ErrorSanitizer()
    return _sanitizer


def sanitize_error(error: Exception, context: Optional[str] = None) -> str:
    """
    Convenience function to sanitize an error message

    Args:
        error: Exception to sanitize
        context: Optional context string

    Returns:
        Safe error message

    Example:
        try:
            process_video(path)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=sanitize_error(e, "video processing")
            )
    """
    return get_sanitizer().sanitize(error, context)


def sanitize_error_dict(error_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convenience function to sanitize an error dictionary

    Args:
        error_dict: Dictionary with error information

    Returns:
        Sanitized dictionary
    """
    return get_sanitizer().sanitize_dict(error_dict)


# Context-specific sanitizers for common operations
def sanitize_upload_error(error: Exception) -> str:
    """Sanitize upload-related errors"""
    return sanitize_error(error, "upload")


def sanitize_processing_error(error: Exception) -> str:
    """Sanitize video processing errors"""
    return sanitize_error(error, "processing")


def sanitize_export_error(error: Exception) -> str:
    """Sanitize export-related errors"""
    return sanitize_error(error, "export")


def sanitize_database_error(error: Exception) -> str:
    """Sanitize database operation errors"""
    return sanitize_error(error, "database operation")


def sanitize_auth_error(error: Exception) -> str:
    """Sanitize authentication errors"""
    return sanitize_error(error, "authentication")
