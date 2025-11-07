"""Tests for src/utils/error_sanitizer.py."""

import os

import pytest

from src.utils.error_sanitizer import ErrorSanitizer, sanitize_error, sanitize_error_dict


class TestErrorSanitizerBehavior:
    def test_production_mode_returns_safe_message(self, monkeypatch):
        monkeypatch.setenv("AUTORESOLVE_ENV", "prod")
        sanitizer = ErrorSanitizer()

        message = sanitizer.sanitize(ValueError("sensitive details"), context="upload")

        assert message == "Invalid input provided during upload"

    def test_development_mode_sanitizes_sensitive_values(self, monkeypatch):
        monkeypatch.setenv("AUTORESOLVE_ENV", "dev")
        sanitizer = ErrorSanitizer()
        error = RuntimeError("/Users/test/secret.txt password=abc123")

        message = sanitizer.sanitize(error, context="export")

        assert message.startswith("Export error")
        assert "/home/user/secret.txt" in message
        assert "password=***" in message

    def test_sanitize_dict_masks_nested_credentials(self):
        sanitizer = ErrorSanitizer(include_details=True)
        payload = {
            "error": "failed",
            "password": "hunter2",
            "details": {"token": "abc", "path": "/Users/dev/app.log"},
        }

        sanitized = sanitizer.sanitize_dict(payload)

        assert sanitized["password"] == "***"
        assert sanitized["details"]["token"] == "***"
        assert sanitized["details"]["path"].startswith("/home/user/")


def test_global_helpers_reuse_singleton(monkeypatch):
    monkeypatch.setenv("AUTORESOLVE_ENV", "dev")
    result = sanitize_error(FileNotFoundError("/var/data/file"), context="download")
    assert "Resource not found" not in result  # dev mode keeps detail
    assert "Download error" in result

    error_payload = sanitize_error_dict({"api_key": "xyz", "message": "ok"})
    assert error_payload["api_key"] == "***"
