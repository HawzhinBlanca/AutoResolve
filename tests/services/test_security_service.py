"""
Comprehensive test suite for SecurityService
Tests all validators, strategies, and edge cases

NOTE: Isolated from native dependencies to prevent segfaults.
"""

import pytest
import sys
from unittest.mock import MagicMock
from fastapi import HTTPException

# Mock any native dependencies before imports
sys.modules['redis'] = MagicMock()

try:
    from src.services.security_service import (
        SecurityService,
        CommandInjectionValidator,
        PathTraversalValidator,
        ScriptInjectionValidator,
        SizeLimitValidator,
        get_security_service,
    )
except ModuleNotFoundError:
    # Fallback for when running from tests directory
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
    from services.security_service import (
        SecurityService,
        CommandInjectionValidator,
        PathTraversalValidator,
        ScriptInjectionValidator,
        SizeLimitValidator,
        get_security_service,
    )


class TestCommandInjectionValidator:
    """Test command injection detection"""

    def test_detects_rm_command(self):
        validator = CommandInjectionValidator()
        with pytest.raises(HTTPException) as exc_info:
            validator.validate("rm -rf /")
        assert exc_info.value.status_code == 422
        assert "command injection" in exc_info.value.detail.lower()

    def test_detects_sudo_command(self):
        validator = CommandInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate("sudo apt install malware")

    def test_detects_eval_function(self):
        validator = CommandInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate("eval(malicious_code)")

    def test_detects_sql_injection(self):
        validator = CommandInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate("'; DROP TABLE users;--")

    def test_allows_safe_content(self):
        validator = CommandInjectionValidator()
        # Should not raise
        validator.validate("This is safe content")
        validator.validate("file_remove_function(item)")  # Not actual rm

    def test_case_insensitive_detection(self):
        validator = CommandInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate("RM -RF /")  # Uppercase

    def test_custom_patterns(self):
        custom_patterns = ["custom_dangerous_pattern"]
        validator = CommandInjectionValidator(patterns=custom_patterns)
        
        with pytest.raises(HTTPException):
            validator.validate("custom_dangerous_pattern in text")


class TestPathTraversalValidator:
    """Test path traversal detection"""

    def test_detects_unix_path_traversal(self):
        validator = PathTraversalValidator()
        with pytest.raises(HTTPException) as exc_info:
            validator.validate("../../../etc/passwd")
        assert exc_info.value.status_code == 422
        assert "path traversal" in exc_info.value.detail.lower()

    def test_detects_windows_path_traversal(self):
        validator = PathTraversalValidator()
        with pytest.raises(HTTPException):
            validator.validate("..\\..\\..\\Windows\\System32")

    def test_detects_etc_passwd_access(self):
        validator = PathTraversalValidator()
        with pytest.raises(HTTPException):
            validator.validate("/etc/passwd")

    def test_allows_safe_paths(self):
        validator = PathTraversalValidator()
        validator.validate("/var/media/videos/video.mp4")
        validator.validate("./local/file.txt")


class TestScriptInjectionValidator:
    """Test XSS/script injection detection"""

    def test_detects_script_tag(self):
        validator = ScriptInjectionValidator()
        with pytest.raises(HTTPException) as exc_info:
            validator.validate("<script>alert('XSS')</script>")
        assert exc_info.value.status_code == 422
        assert "script injection" in exc_info.value.detail.lower()

    def test_detects_javascript_protocol(self):
        validator = ScriptInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate("javascript:alert('XSS')")

    def test_detects_onload_handler(self):
        validator = ScriptInjectionValidator()
        with pytest.raises(HTTPException):
            validator.validate('<img src="x" onload="malicious()">')

    def test_allows_safe_html(self):
        validator = ScriptInjectionValidator()
        validator.validate("<p>This is safe HTML</p>")
        validator.validate("Normal text content")


class TestSizeLimitValidator:
    """Test size limit validation"""

    def test_rejects_oversized_field(self):
        validator = SizeLimitValidator(max_field_size=100)
        oversized_content = "x" * 101
        
        with pytest.raises(HTTPException) as exc_info:
            validator.validate(oversized_content)
        assert exc_info.value.status_code == 422
        assert "size limit" in exc_info.value.detail.lower()

    def test_allows_content_within_limit(self):
        validator = SizeLimitValidator(max_field_size=100)
        valid_content = "x" * 100
        validator.validate(valid_content)  # Should not raise

    def test_custom_size_limits(self):
        validator = SizeLimitValidator(max_field_size=50)
        
        # Within limit
        validator.validate("x" * 50)
        
        # Over limit
        with pytest.raises(HTTPException):
            validator.validate("x" * 51)


class TestSecurityService:
    """Test main SecurityService orchestration"""

    def test_validates_string_input(self):
        service = SecurityService()
        # Should not raise for safe input
        service.validate_input("Safe string content")

    def test_validates_dict_input(self):
        service = SecurityService()
        safe_dict = {"key1": "value1", "key2": "value2"}
        service.validate_input(safe_dict)

    def test_validates_list_input(self):
        service = SecurityService()
        safe_list = ["item1", "item2", "item3"]
        service.validate_input(safe_list)

    def test_detects_malicious_string(self):
        service = SecurityService()
        with pytest.raises(HTTPException):
            service.validate_input("rm -rf /")

    def test_detects_malicious_dict_value(self):
        service = SecurityService()
        malicious_dict = {"command": "rm -rf /", "safe": "value"}
        with pytest.raises(HTTPException):
            service.validate_input(malicious_dict)

    def test_detects_malicious_list_item(self):
        service = SecurityService()
        malicious_list = ["safe1", "../../../etc/passwd", "safe2"]
        with pytest.raises(HTTPException):
            service.validate_input(malicious_list)

    def test_validates_nested_structures(self):
        service = SecurityService()
        nested_data = {
            "level1": {
                "level2": ["item1", "item2"]
            }
        }
        # Should extract and validate all strings
        service.validate_input(nested_data)

    def test_skips_empty_strings(self):
        service = SecurityService()
        # Should not raise for empty/None values
        service.validate_input({"key": ""})
        service.validate_input({"key": None})
        service.validate_input(["", None, "   "])

    def test_validates_object_size(self):
        service = SecurityService()
        # Create oversized dict
        oversized_dict = {f"key{i}": "x" * 1000 for i in range(1000)}
        
        with pytest.raises(HTTPException) as exc_info:
            service.validate_input(oversized_dict)
        assert "request exceeds total size limit" in exc_info.value.detail.lower()

    def test_custom_validators(self):
        """Test dependency injection with custom validators"""
        class CustomValidator:
            def validate(self, content):
                if "forbidden" in content.lower():
                    raise HTTPException(status_code=422, detail="Custom validation failed")
        
        service = SecurityService(validators=[CustomValidator()])
        
        # Should pass custom validation
        service.validate_input("allowed content")
        
        # Should fail custom validation
        with pytest.raises(HTTPException) as exc_info:
            service.validate_input("forbidden content")
        assert "Custom validation failed" in exc_info.value.detail

    def test_multiple_validators_applied(self):
        """All validators should be applied in sequence"""
        service = SecurityService()
        
        # First validator should catch it
        with pytest.raises(HTTPException):
            service.validate_input("rm -rf /")
        
        # Second validator should catch it
        with pytest.raises(HTTPException):
            service.validate_input("../../../etc/passwd")
        
        # Third validator should catch it
        with pytest.raises(HTTPException):
            service.validate_input("<script>alert('XSS')</script>")

    def test_integer_and_float_extraction(self):
        """Test extraction of numeric values for validation"""
        service = SecurityService()
        
        # Numeric values should be converted to strings and validated
        data = {
            "age": 25,
            "price": 19.99,
            "command": "safe",
        }
        service.validate_input(data)


class TestSecurityServiceSingleton:
    """Test singleton pattern"""

    def test_get_security_service_returns_singleton(self):
        service1 = get_security_service()
        service2 = get_security_service()
        assert service1 is service2  # Same instance

    def test_singleton_maintains_state(self):
        service = get_security_service()
        initial_validator_count = len(service.validators)
        
        # Get again
        service2 = get_security_service()
        assert len(service2.validators) == initial_validator_count


class TestEdgeCases:
    """Test edge cases and error handling"""

    def test_none_input(self):
        service = SecurityService()
        # Should not raise for None
        service.validate_input(None)

    def test_empty_dict(self):
        service = SecurityService()
        service.validate_input({})

    def test_empty_list(self):
        service = SecurityService()
        service.validate_input([])

    def test_unicode_content(self):
        service = SecurityService()
        service.validate_input("Unicode content: こんにちは 🎉")

    def test_multiline_content(self):
        service = SecurityService()
        multiline = """
        Line 1
        Line 2
        Line 3
        """
        service.validate_input(multiline)

    def test_whitespace_only(self):
        service = SecurityService()
        service.validate_input("   \t\n   ")  # Should be skipped

    def test_mixed_types_in_list(self):
        service = SecurityService()
        mixed_list = [1, "string", 3.14, None, True, {"key": "value"}]
        service.validate_input(mixed_list)

