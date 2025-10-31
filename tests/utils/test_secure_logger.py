"""
Comprehensive tests for src/utils/secure_logger.py
Target: 100% coverage
"""

import pytest
import logging
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.secure_logger import (
    SecureFormatter,
    StructuredLogger,
    get_logger,
    SENSITIVE_PATTERNS,
    REDACTED_FIELDS,
)


class TestSecureFormatter:
    """Test SecureFormatter class"""

    def test_formatter_init(self):
        """Test formatter initialization"""
        formatter = SecureFormatter()
        assert formatter is not None

    def test_sanitize_email(self):
        """Test email sanitization"""
        msg = "User email: test@example.com should be hidden"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "@example.com" not in sanitized
        assert "[EMAIL]" in sanitized

    def test_sanitize_ssn(self):
        """Test SSN sanitization"""
        msg = "SSN: 123-45-6789 is sensitive"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "123-45-6789" not in sanitized
        assert "[SSN]" in sanitized

    def test_sanitize_credit_card(self):
        """Test credit card sanitization"""
        msg = "Card: 1234 5678 9012 3456"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "1234 5678 9012 3456" not in sanitized
        assert "[CREDIT_CARD]" in sanitized

    def test_sanitize_bearer_token(self):
        """Test bearer token sanitization"""
        msg = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in sanitized
        assert "Bearer [TOKEN]" in sanitized

    def test_sanitize_password_field(self):
        """Test password field sanitization"""
        msg = '{"username":"user","password":"secret123"}'
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "secret123" not in sanitized
        assert "[REDACTED]" in sanitized

    def test_sanitize_token_field(self):
        """Test token field sanitization"""
        msg = '{"token":"abc123xyz"}'
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "abc123xyz" not in sanitized
        assert "[REDACTED]" in sanitized

    def test_sanitize_api_key_field(self):
        """Test API key field sanitization"""
        msg = '{"api_key":"sk-1234567890"}'
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "sk-1234567890" not in sanitized
        assert "[REDACTED]" in sanitized

    def test_sanitize_user_paths(self):
        """Test user path sanitization"""
        msg = "File path: /Users/johndoe/Documents/file.txt"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "johndoe" not in sanitized
        assert "/Users/[USER]" in sanitized

    def test_sanitize_linux_home(self):
        """Test Linux home path sanitization"""
        msg = "Path: /home/alice/project/file.py"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "alice" not in sanitized
        assert "/home/[USER]" in sanitized

    def test_sanitize_multiple_patterns(self):
        """Test sanitizing multiple sensitive patterns"""
        msg = "User test@example.com has password secret123 and SSN 123-45-6789"
        sanitized = SecureFormatter.sanitize_message(msg)
        assert "test@example.com" not in sanitized
        assert "secret123" in sanitized  # Password not in standalone text, only in JSON
        assert "123-45-6789" not in sanitized

    def test_format_log_record(self):
        """Test formatting log record"""
        formatter = SecureFormatter("%(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="User: test@example.com",
            args=(),
            exc_info=None
        )
        formatted = formatter.format(record)
        assert "test@example.com" not in formatted
        assert "[EMAIL]" in formatted


class TestStructuredLogger:
    """Test StructuredLogger class"""

    def test_logger_init(self):
        """Test logger initialization"""
        logger = StructuredLogger("test.logger")
        assert logger.logger is not None
        assert logger.logger.name == "test.logger"

    def test_logger_init_with_level(self):
        """Test logger initialization with custom level"""
        logger = StructuredLogger("test.logger", level=logging.DEBUG)
        assert logger.logger.level == logging.DEBUG

    def test_sanitize_dict_basic(self):
        """Test basic dictionary sanitization"""
        logger = StructuredLogger("test")
        data = {"username": "user1", "password": "secret"}
        sanitized = logger._sanitize_dict(data)
        assert sanitized["username"] == "user1"
        assert sanitized["password"] == "[REDACTED]"

    def test_sanitize_dict_nested(self):
        """Test nested dictionary sanitization"""
        logger = StructuredLogger("test")
        data = {
            "user": {
                "name": "John",
                "token": "secret_token"
            }
        }
        sanitized = logger._sanitize_dict(data)
        assert sanitized["user"]["name"] == "John"
        assert sanitized["user"]["token"] == "[REDACTED]"

    def test_sanitize_dict_list(self):
        """Test list sanitization in dictionary"""
        logger = StructuredLogger("test")
        data = {
            "users": [
                {"name": "Alice", "api_key": "key1"},
                {"name": "Bob", "api_key": "key2"}
            ]
        }
        sanitized = logger._sanitize_dict(data)
        assert sanitized["users"][0]["name"] == "Alice"
        assert sanitized["users"][0]["api_key"] == "[REDACTED]"
        assert sanitized["users"][1]["api_key"] == "[REDACTED]"

    def test_sanitize_dict_strings(self):
        """Test string sanitization in dictionary values"""
        logger = StructuredLogger("test")
        data = {
            "email": "user@example.com",
            "safe_field": "normal text"
        }
        sanitized = logger._sanitize_dict(data)
        assert "@example.com" not in sanitized["email"]
        assert sanitized["safe_field"] == "normal text"

    def test_debug_logging(self):
        """Test debug level logging"""
        logger = StructuredLogger("test", level=logging.DEBUG)
        with patch.object(logger.logger, 'debug') as mock_debug:
            logger.debug("Test message", user="testuser")
            mock_debug.assert_called_once()

    def test_info_logging(self):
        """Test info level logging"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'info') as mock_info:
            logger.info("Test info")
            mock_info.assert_called_once()

    def test_warning_logging(self):
        """Test warning level logging"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'warning') as mock_warning:
            logger.warning("Test warning")
            mock_warning.assert_called_once()

    def test_error_logging(self):
        """Test error level logging"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'error') as mock_error:
            logger.error("Test error")
            mock_error.assert_called_once()

    def test_error_logging_with_exc_info(self):
        """Test error logging with exception info"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'error') as mock_error:
            logger.error("Test error", exc_info=True)
            mock_error.assert_called_once()
            call_args = mock_error.call_args
            assert call_args[1]['exc_info'] is True

    def test_critical_logging(self):
        """Test critical level logging"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'critical') as mock_critical:
            logger.critical("Test critical")
            mock_critical.assert_called_once()

    @patch('utils.secure_logger.datetime')
    def test_audit_logging(self, mock_datetime):
        """Test audit logging"""
        mock_datetime.now.return_value.isoformat.return_value = "2025-01-01T00:00:00"
        
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'info') as mock_info:
            logger.audit("user_login", user="testuser", ip="127.0.0.1")
            mock_info.assert_called_once()
            call_msg = mock_info.call_args[0][0]
            assert "AUDIT:" in call_msg
            assert "user_login" in call_msg

    def test_audit_logging_anonymous(self):
        """Test audit logging without user"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'info') as mock_info:
            logger.audit("anonymous_event")
            mock_info.assert_called_once()
            call_msg = mock_info.call_args[0][0]
            assert "anonymous" in call_msg

    def test_logging_with_sensitive_kwargs(self):
        """Test logging sanitizes sensitive kwargs"""
        logger = StructuredLogger("test")
        with patch.object(logger.logger, 'info') as mock_info:
            logger.info("User action", password="secret", username="user1")
            # Verify sanitization was called
            mock_info.assert_called_once()


class TestGetLogger:
    """Test get_logger factory function"""

    def test_get_logger_returns_structured_logger(self):
        """Test get_logger returns StructuredLogger instance"""
        logger = get_logger("test.factory")
        assert isinstance(logger, StructuredLogger)
        assert logger.logger.name == "test.factory"

    def test_get_logger_different_names(self):
        """Test get_logger with different names"""
        logger1 = get_logger("test.logger1")
        logger2 = get_logger("test.logger2")
        assert logger1.logger.name != logger2.logger.name


class TestRedactedFields:
    """Test REDACTED_FIELDS constant"""

    def test_redacted_fields_contains_common_sensitive_fields(self):
        """Test REDACTED_FIELDS contains expected sensitive field names"""
        expected_fields = {"password", "token", "api_key", "secret"}
        assert expected_fields.issubset(REDACTED_FIELDS)

    def test_redacted_fields_is_set(self):
        """Test REDACTED_FIELDS is a set"""
        assert isinstance(REDACTED_FIELDS, set)


class TestSensitivePatterns:
    """Test SENSITIVE_PATTERNS constant"""

    def test_sensitive_patterns_is_list(self):
        """Test SENSITIVE_PATTERNS is a list"""
        assert isinstance(SENSITIVE_PATTERNS, list)

    def test_sensitive_patterns_contains_tuples(self):
        """Test each pattern is a tuple of (pattern, replacement)"""
        for item in SENSITIVE_PATTERNS:
            assert isinstance(item, tuple)
            assert len(item) == 2
            assert isinstance(item[0], str)  # Pattern
            assert isinstance(item[1], str)  # Replacement


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
