"""
Backend Error Handling - AutoResolve V5.0
APPLE-GRADE: Standardized error handling and responses

Fixes:
- Inconsistent error handling
- Missing error context
- Poor error messages

Architecture:
- Exception hierarchy
- Consistent error responses
- Detailed logging
"""

import logging
import traceback
from typing import Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass
from fastapi import HTTPException, status

logger = logging.getLogger(__name__)


class ErrorCategory(Enum):
    """Error categories for classification"""
    VALIDATION = "validation"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    RATE_LIMIT = "rate_limit"
    PROCESSING = "processing"
    EXTERNAL_SERVICE = "external_service"
    INTERNAL = "internal"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"


@dataclass
class ErrorContext:
    """Error context for detailed logging"""
    category: ErrorCategory
    message: str
    details: Optional[Dict[str, Any]] = None
    task_id: Optional[str] = None
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "category": self.category.value,
            "message": self.message,
            "details": self.details or {},
            "task_id": self.task_id,
            "user_id": self.user_id,
            "request_id": self.request_id
        }


# =============================================================================
# CUSTOM EXCEPTIONS
# =============================================================================

class AutoResolveException(Exception):
    """Base exception for all AutoResolve errors"""
    
    def __init__(
        self,
        message: str,
        category: ErrorCategory = ErrorCategory.INTERNAL,
        details: Optional[Dict] = None,
        status_code: int = 500
    ):
        super().__init__(message)
        self.message = message
        self.category = category
        self.details = details or {}
        self.status_code = status_code
    
    def to_http_exception(self) -> HTTPException:
        """Convert to FastAPI HTTPException"""
        return HTTPException(
            status_code=self.status_code,
            detail={
                "error": self.message,
                "category": self.category.value,
                "details": self.details
            }
        )


class ValidationError(AutoResolveException):
    """Validation error (400)"""
    
    def __init__(self, message: str, field: Optional[str] = None, **kwargs):
        details = {"field": field} if field else {}
        details.update(kwargs)
        super().__init__(
            message=message,
            category=ErrorCategory.VALIDATION,
            details=details,
            status_code=status.HTTP_400_BAD_REQUEST
        )


class AuthenticationError(AutoResolveException):
    """Authentication error (401)"""
    
    def __init__(self, message: str = "Authentication required", **kwargs):
        super().__init__(
            message=message,
            category=ErrorCategory.AUTHENTICATION,
            details=kwargs,
            status_code=status.HTTP_401_UNAUTHORIZED
        )


class AuthorizationError(AutoResolveException):
    """Authorization error (403)"""
    
    def __init__(self, message: str = "Insufficient permissions", **kwargs):
        super().__init__(
            message=message,
            category=ErrorCategory.AUTHORIZATION,
            details=kwargs,
            status_code=status.HTTP_403_FORBIDDEN
        )


class NotFoundError(AutoResolveException):
    """Resource not found (404)"""
    
    def __init__(self, resource: str, resource_id: Optional[str] = None):
        message = f"{resource} not found"
        if resource_id:
            message += f": {resource_id}"
        
        super().__init__(
            message=message,
            category=ErrorCategory.NOT_FOUND,
            details={"resource": resource, "resource_id": resource_id},
            status_code=status.HTTP_404_NOT_FOUND
        )


class ConflictError(AutoResolveException):
    """Resource conflict (409)"""
    
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message=message,
            category=ErrorCategory.CONFLICT,
            details=kwargs,
            status_code=status.HTTP_409_CONFLICT
        )


class RateLimitError(AutoResolveException):
    """Rate limit exceeded (429)"""
    
    def __init__(self, message: str = "Rate limit exceeded", retry_after: Optional[int] = None):
        details = {}
        if retry_after:
            details["retry_after_seconds"] = retry_after
        
        super().__init__(
            message=message,
            category=ErrorCategory.RATE_LIMIT,
            details=details,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS
        )


class ProcessingError(AutoResolveException):
    """Processing error (500)"""
    
    def __init__(self, message: str, task_id: Optional[str] = None, **kwargs):
        details = {"task_id": task_id} if task_id else {}
        details.update(kwargs)
        
        super().__init__(
            message=message,
            category=ErrorCategory.PROCESSING,
            details=details,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


class ExternalServiceError(AutoResolveException):
    """External service error (502/503)"""
    
    def __init__(self, service: str, message: str, **kwargs):
        super().__init__(
            message=f"{service} error: {message}",
            category=ErrorCategory.EXTERNAL_SERVICE,
            details={"service": service, **kwargs},
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE
        )


class TimeoutError(AutoResolveException):
    """Operation timeout (504)"""
    
    def __init__(self, operation: str, timeout_seconds: int):
        super().__init__(
            message=f"{operation} timed out after {timeout_seconds}s",
            category=ErrorCategory.TIMEOUT,
            details={"operation": operation, "timeout_seconds": timeout_seconds},
            status_code=status.HTTP_504_GATEWAY_TIMEOUT
        )


class ResourceExhaustedError(AutoResolveException):
    """Resource exhausted (503)"""
    
    def __init__(self, resource: str, message: str):
        super().__init__(
            message=f"{resource} exhausted: {message}",
            category=ErrorCategory.RESOURCE_EXHAUSTED,
            details={"resource": resource},
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE
        )


# =============================================================================
# ERROR HANDLER
# =============================================================================

class ErrorHandler:
    """
    Centralized error handling
    FIXES: Inconsistent error handling across backend
    """
    
    @staticmethod
    def handle_exception(
        exc: Exception,
        context: Optional[str] = None,
        task_id: Optional[str] = None,
        raise_http: bool = True
    ) -> Optional[HTTPException]:
        """
        Handle any exception with consistent logging and response
        
        Args:
            exc: The exception
            context: Additional context (e.g., "processing video")
            task_id: Task ID for tracking
            raise_http: Whether to raise HTTPException
        
        Returns: HTTPException if raise_http=False, otherwise raises
        """
        # Log with full context
        prefix = f"[Task {task_id}] " if task_id else ""
        context_msg = f" ({context})" if context else ""
        
        # Handle AutoResolve exceptions
        if isinstance(exc, AutoResolveException):
            logger.error(f"{prefix}{exc.message}{context_msg}", extra={
                "category": exc.category.value,
                "details": exc.details,
                "task_id": task_id
            })
            
            if raise_http:
                raise exc.to_http_exception()
            return exc.to_http_exception()
        
        # Handle FastAPI HTTPException
        if isinstance(exc, HTTPException):
            logger.error(f"{prefix}HTTP {exc.status_code}: {exc.detail}{context_msg}")
            if raise_http:
                raise exc
            return exc
        
        # Handle unknown exceptions
        logger.error(
            f"{prefix}Unexpected error{context_msg}: {type(exc).__name__}: {exc}",
            exc_info=True
        )
        
        # Don't expose internal errors in production
        from src.backend.constants import IS_PRODUCTION
        
        if IS_PRODUCTION:
            detail = "An internal error occurred"
        else:
            detail = f"{type(exc).__name__}: {str(exc)}"
        
        http_exc = HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail
        )
        
        if raise_http:
            raise http_exc
        return http_exc
    
    @staticmethod
    def log_error(
        message: str,
        category: ErrorCategory,
        exc: Optional[Exception] = None,
        **context
    ) -> None:
        """Log error with structured context"""
        extra = {
            "category": category.value,
            **context
        }
        
        if exc:
            logger.error(message, exc_info=exc, extra=extra)
        else:
            logger.error(message, extra=extra)
    
    @staticmethod
    def create_error_response(
        message: str,
        category: ErrorCategory,
        status_code: int = 500,
        **details
    ) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            "error": message,
            "category": category.value,
            "details": details,
            "success": False
        }


# =============================================================================
# ERROR RESPONSE BUILDERS
# =============================================================================

class ErrorResponse:
    """Standardized error response builders"""
    
    @staticmethod
    def validation_error(message: str, field: Optional[str] = None) -> HTTPException:
        """Build validation error response"""
        return ValidationError(message, field=field).to_http_exception()
    
    @staticmethod
    def not_found(resource: str, resource_id: Optional[str] = None) -> HTTPException:
        """Build not found error response"""
        return NotFoundError(resource, resource_id).to_http_exception()
    
    @staticmethod
    def unauthorized(message: str = "Authentication required") -> HTTPException:
        """Build unauthorized error response"""
        return AuthenticationError(message).to_http_exception()
    
    @staticmethod
    def forbidden(message: str = "Insufficient permissions") -> HTTPException:
        """Build forbidden error response"""
        return AuthorizationError(message).to_http_exception()
    
    @staticmethod
    def rate_limited(retry_after: Optional[int] = None) -> HTTPException:
        """Build rate limit error response"""
        return RateLimitError(retry_after=retry_after).to_http_exception()
    
    @staticmethod
    def processing_error(message: str, task_id: Optional[str] = None) -> HTTPException:
        """Build processing error response"""
        return ProcessingError(message, task_id=task_id).to_http_exception()
    
    @staticmethod
    def timeout(operation: str, timeout_seconds: int) -> HTTPException:
        """Build timeout error response"""
        return TimeoutError(operation, timeout_seconds).to_http_exception()


# Global error handler instance
error_handler = ErrorHandler()

