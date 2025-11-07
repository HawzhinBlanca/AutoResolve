"""Unit tests for src/services/security_service.py validators."""

import json
from typing import List

import pytest
from fastapi import HTTPException

from src.services.security_service import (
    CommandInjectionValidator,
    PathTraversalValidator,
    ScriptInjectionValidator,
    SecurityService,
    SecurityValidator,
    SizeLimitValidator,
)


class RecordingValidator(SecurityValidator):
    """Collects text inputs to assert extraction behaviour."""

    def __init__(self):
        self.messages: List[str] = []

    def validate(
        self, content: str
    ) -> None:  # pragma: no cover - behaviour validated via side effects
        self.messages.append(content)


def test_command_injection_validator_blocks_patterns():
    validator = CommandInjectionValidator(patterns=["rm -rf"])

    with pytest.raises(HTTPException) as exc:
        validator.validate("Please run rm -rf /tmp")

    assert exc.value.status_code == 422
    assert "command injection" in exc.value.detail


def test_path_and_script_validators_detect_attacks():
    path_validator = PathTraversalValidator(patterns=["/etc/passwd"])
    script_validator = ScriptInjectionValidator(patterns=["<script"])

    with pytest.raises(HTTPException):
        path_validator.validate("../../../../etc/passwd")

    with pytest.raises(HTTPException):
        script_validator.validate("<script>alert('xss')</script>")


def test_security_service_extracts_and_scans_nested_content():
    recorder = RecordingValidator()
    service = SecurityService(validators=[recorder])

    payload = {
        "title": "Hello",
        "count": 3,
        "metadata": ["alpha", 9, None],
        "nested": {"status": "ok"},
    }

    service.validate_input(payload)
    service.validate_input(payload["metadata"])
    service.validate_input(payload["nested"])

    assert "Hello" in recorder.messages
    assert "3" in recorder.messages  # ints converted to strings
    assert "alpha" in recorder.messages
    assert "9" in recorder.messages
    assert "ok" in recorder.messages


def test_size_limit_validator_rejects_large_field(monkeypatch):
    monkeypatch.setattr("src.services.security_service.MAX_FIELD_SIZE_BYTES", 10)
    monkeypatch.setattr("src.services.security_service.MAX_REQUEST_SIZE_BYTES", 100)

    service = SecurityService(
        validators=[SizeLimitValidator(max_field_size=10, max_request_size=100)]
    )

    with pytest.raises(HTTPException) as exc:
        service.validate_input("x" * 11)

    assert "size limit" in exc.value.detail


def test_security_service_rejects_request_exceeding_total_limit(monkeypatch):
    monkeypatch.setattr("src.services.security_service.MAX_FIELD_SIZE_BYTES", 100)
    monkeypatch.setattr("src.services.security_service.MAX_REQUEST_SIZE_BYTES", 120)

    service = SecurityService(
        validators=[SizeLimitValidator(max_field_size=100, max_request_size=120)]
    )

    bulky = {"a": "a" * 80, "b": "b" * 80}

    with pytest.raises(HTTPException) as exc:
        service.validate_input(bulky)

    assert "request exceeds" in exc.value.detail
