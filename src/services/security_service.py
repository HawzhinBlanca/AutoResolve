"""
Security Service - Enterprise-grade security validation with strategy pattern
Follows SRP, Strategy Pattern, and DRY principles
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from src.backend.constants import (
    MAX_FIELD_SIZE_BYTES,
    MAX_REQUEST_SIZE_BYTES,
    SECURITY_COMMAND_INJECTION_PATTERNS,
    SECURITY_PATH_TRAVERSAL_PATTERNS,
    SECURITY_SCRIPT_INJECTION_PATTERNS,
)

logger = logging.getLogger(__name__)


class SecurityValidator(ABC):
    """Abstract base for security validation strategies"""

    @abstractmethod
    def validate(self, content: str) -> None:
        """Validate content, raise HTTPException if malicious"""
        pass


class CommandInjectionValidator(SecurityValidator):
    """Detects command injection patterns"""

    def __init__(self, patterns: Optional[List[str]] = None):
        self.patterns = patterns or SECURITY_COMMAND_INJECTION_PATTERNS

    def validate(self, content: str) -> None:
        content_lower = content.lower().strip()
        for pattern in self.patterns:
            if pattern.lower() in content_lower:
                logger.warning(
                    f"Command injection attempt detected: {pattern}",
                    extra={"pattern": pattern, "content_preview": content[:50]},
                )
                raise HTTPException(
                    status_code=422,
                    detail=f"Security scan rejected: command injection pattern detected ({pattern})",
                )


class PathTraversalValidator(SecurityValidator):
    """Detects path traversal attacks"""

    def __init__(self, patterns: Optional[List[str]] = None):
        self.patterns = patterns or SECURITY_PATH_TRAVERSAL_PATTERNS

    def validate(self, content: str) -> None:
        content_lower = content.lower().strip()
        for pattern in self.patterns:
            if pattern.lower() in content_lower:
                logger.warning(
                    f"Path traversal attempt detected: {pattern}",
                    extra={"pattern": pattern, "content_preview": content[:50]},
                )
                raise HTTPException(
                    status_code=422,
                    detail="Security scan rejected: path traversal attempt detected",
                )


class ScriptInjectionValidator(SecurityValidator):
    """Detects script injection (XSS) attempts"""

    def __init__(self, patterns: Optional[List[str]] = None):
        self.patterns = patterns or SECURITY_SCRIPT_INJECTION_PATTERNS

    def validate(self, content: str) -> None:
        content_lower = content.lower().strip()
        for pattern in self.patterns:
            if pattern.lower() in content_lower:
                logger.warning(
                    f"Script injection attempt detected: {pattern}",
                    extra={"pattern": pattern, "content_preview": content[:50]},
                )
                raise HTTPException(
                    status_code=422,
                    detail="Security scan rejected: script injection attempt detected",
                )


class SizeLimitValidator(SecurityValidator):
    """Validates content size to prevent DoS"""

    def __init__(
        self,
        max_field_size: int = MAX_FIELD_SIZE_BYTES,
        max_request_size: int = MAX_REQUEST_SIZE_BYTES,
    ):
        self.max_field_size = max_field_size
        self.max_request_size = max_request_size

    def validate(self, content: str) -> None:
        if len(content) > self.max_field_size:
            logger.warning(
                f"Size limit exceeded: {len(content)} > {self.max_field_size}",
                extra={"content_size": len(content), "limit": self.max_field_size},
            )
            raise HTTPException(
                status_code=422,
                detail=f"Security scan rejected: input exceeds size limit ({self.max_field_size} bytes)",
            )


class SecurityService:
    """
    Centralized security validation service using strategy pattern.
    Supports dependency injection and extensible validation strategies.
    """

    def __init__(self, validators: Optional[List[SecurityValidator]] = None):
        """
        Initialize security service with configurable validators.

        Args:
            validators: List of security validators to apply (default: all built-in)
        """
        self.validators = validators or self._default_validators()

    def _default_validators(self) -> List[SecurityValidator]:
        """Get default security validator stack"""
        return [
            CommandInjectionValidator(),
            PathTraversalValidator(),
            ScriptInjectionValidator(),
            SizeLimitValidator(),
        ]

    def validate_input(self, data: Any) -> None:
        """
        Validate input data through all security layers.

        Args:
            data: Input to validate (str, dict, list, or Any)

        Raises:
            HTTPException: If malicious content detected
        """
        text_content = self._extract_text_content(data)

        for text in text_content:
            if not isinstance(text, str) or not text.strip():
                continue

            # Apply all validators in sequence
            for validator in self.validators:
                validator.validate(text)

        # Additional object-level validation for dicts
        if isinstance(data, dict):
            self._validate_object_size(data)

    def _extract_text_content(self, data: Any) -> List[str]:
        """Extract all text content from data structure for validation"""
        if isinstance(data, str):
            return [data]

        if isinstance(data, dict):
            texts = []
            for k, v in data.items():
                texts.extend(self._extract_text_content(k))
                texts.extend(self._extract_text_content(v))
            return texts

        if isinstance(data, list):
            texts = []
            for item in data:
                texts.extend(self._extract_text_content(item))
            return texts


        return []

    def _validate_object_size(self, obj: Dict) -> None:
        """Validate total object size to prevent DoS"""
        total_size = len(str(obj))
        if total_size > MAX_REQUEST_SIZE_BYTES:
            logger.warning(
                f"Request size limit exceeded: {total_size} > {MAX_REQUEST_SIZE_BYTES}",
                extra={"request_size": total_size, "limit": MAX_REQUEST_SIZE_BYTES},
            )
            raise HTTPException(
                status_code=422,
                detail=f"Security scan rejected: request exceeds total size limit ({MAX_REQUEST_SIZE_BYTES} bytes)",
            )


# Singleton instance for application-wide use
_security_service: Optional[SecurityService] = None


def get_security_service() -> SecurityService:
    """
    Get or create singleton security service instance.
    Suitable for dependency injection in FastAPI.
    """
    global _security_service
    if _security_service is None:
        _security_service = SecurityService()
    return _security_service
