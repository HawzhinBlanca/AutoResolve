"""
Unit tests for _pytector_scan security function
Tests all 5 security layers
"""

# Import the function to test
# Note: This requires the backend to be importable
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_pytector_scan_command_injection():
    """Test Layer 1: Command injection detection"""
    from backend_service_final import _pytector_scan

    # Test command injection patterns
    dangerous_inputs = [
        "rm -rf /",
        "sudo rm -rf",
        "exec(malicious_code)",
        "eval(user_input)",
        "__import__('os').system('ls')",
        "DROP TABLE users",
    ]

    for dangerous_input in dangerous_inputs:
        with pytest.raises(HTTPException) as exc_info:
            _pytector_scan(dangerous_input)
        assert exc_info.value.status_code == 422
        assert "command injection" in exc_info.value.detail.lower()


def test_pytector_scan_path_traversal():
    """Test Layer 2: Path traversal detection"""
    from backend_service_final import _pytector_scan

    # Test path traversal patterns
    dangerous_paths = [
        "../../../etc/passwd",
        "..\\..\\..\\Windows\\System32",
        "/etc/passwd",
        "/etc/shadow",
    ]

    for dangerous_path in dangerous_paths:
        with pytest.raises(HTTPException) as exc_info:
            _pytector_scan(dangerous_path)
        assert exc_info.value.status_code == 422
        assert "security scan rejected" in exc_info.value.detail.lower() or "path traversal" in exc_info.value.detail.lower()


def test_pytector_scan_script_injection():
    """Test Layer 3: Script injection detection"""
    from backend_service_final import _pytector_scan

    # Test script injection patterns
    dangerous_scripts = [
        "<script>alert('xss')</script>",
        "javascript:void(0)",
        "<img onload=alert(1)>",
        "<body onerror=alert(1)>",
    ]

    for dangerous_script in dangerous_scripts:
        with pytest.raises(HTTPException) as exc_info:
            _pytector_scan(dangerous_script)
        assert exc_info.value.status_code == 422
        assert "security scan rejected" in exc_info.value.detail.lower() or "script injection" in exc_info.value.detail.lower()


def test_pytector_scan_size_limits():
    """Test Layer 4: Size limit enforcement"""
    from backend_service_final import MAX_FIELD_SIZE, _pytector_scan

    # Test field size limit
    oversized_input = "A" * (MAX_FIELD_SIZE + 1)

    with pytest.raises(HTTPException) as exc_info:
        _pytector_scan(oversized_input)
    assert exc_info.value.status_code == 422
    assert "size limit" in exc_info.value.detail.lower() or "security scan rejected" in exc_info.value.detail.lower()


def test_pytector_scan_object_structure():
    """Test Layer 5: Object structure validation"""
    from backend_service_final import MAX_REQUEST_SIZE, _pytector_scan

    # Test total request size limit
    large_dict = {"key" + str(i): "value" * 1000 for i in range(1000)}

    with pytest.raises(HTTPException) as exc_info:
        _pytector_scan(large_dict)
    assert exc_info.value.status_code == 422
    assert "total size limit" in exc_info.value.detail.lower() or "security scan rejected" in exc_info.value.detail.lower()


def test_pytector_scan_safe_inputs():
    """Test that safe inputs pass through"""
    from backend_service_final import _pytector_scan

    # Test safe inputs
    safe_inputs = [
        "normal_text",
        {"video_path": "/path/to/video.mp4"},
        ["item1", "item2", "item3"],
        123,
        True,
        None,
    ]

    for safe_input in safe_inputs:
        # Should not raise any exception
        _pytector_scan(safe_input)


def test_pytector_scan_dict_values():
    """Test scanning of dictionary values"""
    from backend_service_final import _pytector_scan

    # Test dict with dangerous value
    dangerous_dict = {"command": "rm -rf /"}

    with pytest.raises(HTTPException) as exc_info:
        _pytector_scan(dangerous_dict)
    assert exc_info.value.status_code == 422


def test_pytector_scan_list_items():
    """Test scanning of list items"""
    from backend_service_final import _pytector_scan

    # Test list with dangerous item
    dangerous_list = ["safe_item", "exec(malicious_code)"]

    with pytest.raises(HTTPException) as exc_info:
        _pytector_scan(dangerous_list)
    assert exc_info.value.status_code == 422


def test_pytector_scan_nested_structures():
    """Test scanning of nested data structures"""
    from backend_service_final import _pytector_scan

    # Test nested dict with dangerous value
    nested_dangerous = {"outer": {"inner": {"command": "rm -rf /"}}}

    with pytest.raises(HTTPException) as exc_info:
        _pytector_scan(nested_dangerous)
    assert exc_info.value.status_code == 422

