"""Tests for utils/exceptions.py"""
import pytest
from src.utils.exceptions import (
    AutoResolveError,
    ValidationError,
    SecurityError,
    ProcessingError,
    BackendError,
    RateLimitError,
    AuthenticationError
)


class TestAutoResolveError:
    """Test base exception"""
    
    def test_error_creation(self):
        """Test creating error"""
        error = AutoResolveError("Test error", {"key": "value"})
        
        assert error.message == "Test error"
        assert error.details == {"key": "value"}
    
    def test_to_http_exception(self):
        """Test converting to HTTP exception"""
        error = AutoResolveError("Test error")
        http_exc = error.to_http_exception(400)
        
        assert http_exc.status_code == 400
        assert http_exc.detail["error"] == "AutoResolveError"


class TestValidationError:
    """Test validation error"""
    
    def test_validation_error(self):
        """Test validation error"""
        error = ValidationError("Invalid input")
        assert isinstance(error, AutoResolveError)


class TestSecurityError:
    """Test security error"""
    
    def test_security_error(self):
        """Test security error"""
        error = SecurityError("Security violation")
        assert isinstance(error, AutoResolveError)
        assert "Security check failed" in error.message or "Security violation" in error.message


class TestRateLimitError:
    """Test rate limit error"""
    
    def test_rate_limit_error(self):
        """Test rate limit error"""
        error = RateLimitError(retry_after=60)
        
        assert error.message == "Rate limit exceeded"
        assert error.details.get("retry_after") == 60


pytestmark = pytest.mark.unit

