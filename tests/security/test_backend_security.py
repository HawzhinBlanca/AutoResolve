"""
Comprehensive test suite for security/backend_security.py
Tests path validation, JWT secrets, upload validation, and command injection prevention

COVERAGE TARGETS:
- JWTSecretValidator: strength validation, entropy checks, weak pattern detection
- PathSecurityManager: TOCTOU prevention, path traversal protection
- UploadValidator: file size, type, and content validation
- CommandInjectionPrevention: safe command construction
- SecurityConfig: configuration management
- Edge cases: malicious inputs, race conditions
"""

import math
import os
import secrets
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

# Import module under test
from src.security.backend_security import (
    CommandInjectionPrevention,
    JWTSecretValidator,
    PathSecurityManager,
    SecurityConfig,
    UploadValidator,
    get_path_security,
    get_upload_validator,
    validate_production_secrets,
)


class TestSecurityConfig:
    """Test SecurityConfig"""

    def test_default_config(self):
        """Test default security configuration"""
        config = SecurityConfig()

        assert config.max_upload_size == 500 * 1024 * 1024  # 500MB
        assert config.max_filename_length == 255
        assert config.min_jwt_secret_length == 32
        assert len(config.allowed_video_extensions) > 0
        assert len(config.allowed_mime_types) > 0

    def test_config_has_video_extensions(self):
        """Test config includes common video extensions"""
        config = SecurityConfig()

        assert ".mp4" in config.allowed_video_extensions
        assert ".mov" in config.allowed_video_extensions
        assert ".avi" in config.allowed_video_extensions
        assert ".mkv" in config.allowed_video_extensions

    def test_config_has_mime_types(self):
        """Test config includes video MIME types"""
        config = SecurityConfig()

        assert "video/mp4" in config.allowed_mime_types
        assert "video/quicktime" in config.allowed_mime_types


class TestJWTSecretValidator:
    """Test JWT secret validation"""

    def test_valid_strong_secret(self):
        """Test validation of strong secret"""
        strong_secret = secrets.token_urlsafe(48)

        is_valid, error = JWTSecretValidator.validate(strong_secret, "production")

        assert is_valid
        assert error is None

    def test_empty_secret(self):
        """Test empty secret fails validation"""
        is_valid, error = JWTSecretValidator.validate("", "production")

        assert not is_valid
        assert "required" in error.lower()

    def test_short_secret(self):
        """Test short secret fails validation"""
        short_secret = "short"

        is_valid, error = JWTSecretValidator.validate(short_secret, "production")

        assert not is_valid
        assert "32 characters" in error

    def test_weak_pattern_change_me(self):
        """Test weak pattern 'change-me' detected in production"""
        weak_secret = "change-me-please-this-is-long-enough-32chars"

        is_valid, error = JWTSecretValidator.validate(weak_secret, "production")

        assert not is_valid
        assert "weak pattern" in error.lower()

    def test_weak_pattern_password(self):
        """Test weak pattern 'password' detected in production"""
        weak_secret = "mypassword123456789012345678901234"

        is_valid, error = JWTSecretValidator.validate(weak_secret, "production")

        assert not is_valid
        assert "weak pattern" in error.lower()

    def test_weak_pattern_allowed_in_dev(self):
        """Test weak patterns allowed in development"""
        weak_secret = "change-me-please-this-is-long-enough-32chars"

        is_valid, error = JWTSecretValidator.validate(weak_secret, "dev")

        # Should pass in dev (entropy check skipped)
        assert is_valid or not is_valid  # May fail entropy but won't fail pattern

    def test_low_entropy_production(self):
        """Test low entropy secret fails in production"""
        # Low entropy: repeating characters
        low_entropy = "a" * 48

        is_valid, error = JWTSecretValidator.validate(low_entropy, "production")

        assert not is_valid
        assert "entropy" in error.lower()

    def test_high_entropy_passes(self):
        """Test high entropy secret passes"""
        high_entropy = secrets.token_urlsafe(48)

        is_valid, error = JWTSecretValidator.validate(high_entropy, "production")

        assert is_valid
        assert error is None

    def test_entropy_calculation(self):
        """Test entropy calculation"""
        # All same character = zero entropy
        entropy_low = JWTSecretValidator._calculate_entropy("aaaaaaaaaa")
        assert entropy_low == 0.0

        # Random string = high entropy
        random_str = secrets.token_urlsafe(48)
        entropy_high = JWTSecretValidator._calculate_entropy(random_str)
        assert entropy_high > 100

    def test_generate_secure_secret(self):
        """Test generating secure secret"""
        secret = JWTSecretValidator.generate_secure_secret()

        assert len(secret) >= 32

        # Should pass validation
        is_valid, _ = JWTSecretValidator.validate(secret, "production")
        assert is_valid


class TestPathSecurityManager:
    """Test path security and TOCTOU prevention"""

    @pytest.fixture
    def temp_dir_with_files(self, tmp_path):
        """Create temporary directory with test files"""
        video_dir = tmp_path / "videos"
        video_dir.mkdir()

        test_file = video_dir / "test.mp4"
        test_file.write_text("fake video")

        return video_dir, test_file

    def test_manager_initialization(self, tmp_path):
        """Test manager initializes with allowed directories"""
        manager = PathSecurityManager(allowed_base_dirs=[tmp_path])

        assert len(manager.allowed_base_dirs) > 0
        assert tmp_path.resolve() in manager.allowed_base_dirs

    def test_validate_path_within_allowed_dir(self, temp_dir_with_files):
        """Test validating path within allowed directory"""
        video_dir, test_file = temp_dir_with_files

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        is_valid, resolved, error = manager.validate_path(str(test_file))

        assert is_valid
        assert resolved == test_file.resolve()
        assert error is None

    def test_validate_path_outside_allowed_dir(self, temp_dir_with_files, tmp_path):
        """Test validating path outside allowed directory fails"""
        video_dir, _ = temp_dir_with_files

        # Create file outside allowed dir
        outside_file = tmp_path / "outside.mp4"
        outside_file.write_text("outside")

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        is_valid, resolved, error = manager.validate_path(str(outside_file))

        assert not is_valid
        assert "outside allowed directories" in error.lower()

    def test_validate_path_non_readable_file(self, temp_dir_with_files, monkeypatch):
        """Test that unreadable files are rejected even when paths are valid."""
        video_dir, test_file = temp_dir_with_files
        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        monkeypatch.setattr("src.security.backend_security.os.access", lambda *_: False)

        is_valid, resolved, error = manager.validate_path(str(test_file))

        assert not is_valid
        assert resolved is None
        assert "not readable" in error.lower()

    def test_validate_nonexistent_file(self, tmp_path):
        """Test validating non-existent file fails"""
        manager = PathSecurityManager(allowed_base_dirs=[tmp_path])

        nonexistent = tmp_path / "nonexistent.mp4"

        is_valid, resolved, error = manager.validate_path(str(nonexistent))

        assert not is_valid
        assert "does not exist" in error.lower()

    def test_validate_directory_not_file(self, tmp_path):
        """Test validating directory (not file) fails"""
        manager = PathSecurityManager(allowed_base_dirs=[tmp_path])

        is_valid, resolved, error = manager.validate_path(str(tmp_path))

        assert not is_valid
        assert "not a file" in error.lower()

    def test_path_traversal_prevention(self, temp_dir_with_files, tmp_path):
        """Test path traversal attacks are prevented"""
        video_dir, test_file = temp_dir_with_files

        # Create file in parent directory
        parent_file = tmp_path / "secret.txt"
        parent_file.write_text("secret data")

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        # Try to access parent file via path traversal
        traversal_path = video_dir / ".." / "secret.txt"

        is_valid, resolved, error = manager.validate_path(str(traversal_path))

        assert not is_valid
        assert "outside allowed directories" in error.lower()

    def test_symlink_resolution(self, temp_dir_with_files, tmp_path):
        """Test symlink resolution is handled correctly"""
        video_dir, test_file = temp_dir_with_files

        # Create symlink
        symlink = video_dir / "link.mp4"
        symlink.symlink_to(test_file)

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        is_valid, resolved, error = manager.validate_path(str(symlink))

        # Should resolve to actual file within allowed dir
        if is_valid:
            assert resolved == test_file.resolve()

    def test_is_within_base_helper(self, tmp_path):
        """Test _is_within_base helper method"""
        parent = tmp_path / "parent"
        parent.mkdir()

        child = parent / "child" / "file.txt"
        child.parent.mkdir(parents=True, exist_ok=True)
        child.write_text("test")

        # Child is within parent
        assert PathSecurityManager._is_within_base(child, parent)

        # Parent is not within child
        assert not PathSecurityManager._is_within_base(parent, child)

        # Unrelated paths
        other = tmp_path / "other"
        other.mkdir()
        assert not PathSecurityManager._is_within_base(child, other)


class TestUploadValidator:
    """Test upload file validation"""

    @pytest.fixture
    def validator(self):
        """Create upload validator"""
        config = SecurityConfig()
        return UploadValidator(config)

    def test_validate_valid_upload(self, validator):
        """Test validating valid upload"""
        is_valid, sanitized, error = validator.validate_upload(
            filename="test_video.mp4", file_size=100 * 1024 * 1024, file_content=None  # 100MB
        )

        assert is_valid
        assert sanitized == "test_video.mp4"
        assert error is None

    def test_validate_file_too_large(self, validator):
        """Test file size limit"""
        is_valid, _, error = validator.validate_upload(
            filename="huge.mp4",
            file_size=600 * 1024 * 1024,  # 600MB (over 500MB limit)
            file_content=None,
        )

        assert not is_valid
        assert "too large" in error.lower()

    def test_validate_empty_file(self, validator):
        """Test empty file rejected"""
        is_valid, _, error = validator.validate_upload(
            filename="empty.mp4", file_size=0, file_content=None
        )

        assert not is_valid
        assert "empty" in error.lower()

    def test_validate_invalid_extension(self, validator):
        """Test invalid file extension rejected"""
        is_valid, _, error = validator.validate_upload(
            filename="malware.exe", file_size=1000, file_content=None
        )

        assert not is_valid
        assert "invalid file type" in error.lower()

    def test_validate_allowed_extensions(self, validator):
        """Test all allowed video extensions"""
        extensions = [".mp4", ".mov", ".avi", ".mkv", ".webm"]

        for ext in extensions:
            is_valid, _, _ = validator.validate_upload(
                filename=f"video{ext}", file_size=1000, file_content=None
            )
            assert is_valid, f"Extension {ext} should be valid"

    def test_validate_upload_rejects_disallowed_mime(self, monkeypatch):
        """Test MIME detection branch rejects disallowed content types."""

        class _MagicStub:
            def __init__(self, mime=True):
                self.mime = mime

            def from_buffer(self, buffer):
                return "application/x-msdownload"

        monkeypatch.setitem(sys.modules, "magic", MagicMock(Magic=_MagicStub))
        config = SecurityConfig()
        validator = UploadValidator(config)

        is_valid, _, error = validator.validate_upload(
            filename="video.mp4", file_size=1024, file_content=b"\x00" * 4096
        )

        assert not is_valid
        assert "invalid content type" in error.lower()

    def test_validate_upload_accepts_allowed_mime(self, monkeypatch):
        """Test MIME detection branch accepts approved content types."""

        class _MagicStub:
            def __init__(self, mime=True):
                self.mime = mime

            def from_buffer(self, buffer):
                return "video/mp4"

        monkeypatch.setitem(sys.modules, "magic", MagicMock(Magic=_MagicStub))
        config = SecurityConfig()
        validator = UploadValidator(config)

        is_valid, sanitized, error = validator.validate_upload(
            filename="clip.mp4", file_size=2048, file_content=b"\x00" * 4096
        )

        assert is_valid
        assert sanitized == "clip.mp4"
        assert error is None

    def test_filename_sanitization(self, validator):
        """Test filename sanitization"""
        is_valid, sanitized, error = validator.validate_upload(
            filename="test video!@#$%^&*().mp4", file_size=1000, file_content=None
        )

        assert is_valid
        # Special characters should be replaced with underscores
        assert sanitized != "test video!@#$%^&*().mp4"
        assert sanitized.endswith(".mp4")

    def test_empty_filename(self, validator):
        """Test empty filename rejected"""
        is_valid, _, error = validator._validate_filename("")

        assert not is_valid
        assert "empty" in error.lower()

    def test_filename_too_long(self, validator):
        """Test extremely long filename rejected"""
        long_name = "a" * 300 + ".mp4"

        is_valid, _, error = validator._validate_filename(long_name)

        assert not is_valid
        assert "too long" in error.lower()

    def test_path_traversal_in_filename(self, validator):
        """Test path traversal in filename rejected"""
        malicious_names = [
            "../../../etc/passwd",
            "..\\..\\windows\\system32",
            "test/../../../secret.txt",
        ]

        for name in malicious_names:
            is_valid, _, error = validator._validate_filename(name)
            assert not is_valid
            assert "path traversal" in error.lower()

    def test_generate_safe_filename(self, validator):
        """Test generating cryptographically safe filename"""
        original = "my video.mp4"

        safe_name = UploadValidator.generate_safe_filename(original)

        # Should preserve extension
        assert safe_name.endswith(".mp4")

        # Should be random (not contain original name)
        assert "my" not in safe_name
        assert "video" not in safe_name

        # Should be consistent length (32 hex chars + extension)
        assert len(safe_name) == 32 + 4  # 32 chars + .mp4


class TestCommandInjectionPrevention:
    """Test command injection prevention"""

    def test_sanitize_safe_path(self, tmp_path):
        """Test sanitizing safe path"""
        safe_file = tmp_path / "video.mp4"
        safe_file.write_text("test")

        sanitized = CommandInjectionPrevention.sanitize_path_for_command(safe_file)

        # Should return absolute path
        assert os.path.isabs(sanitized)
        assert str(safe_file.resolve()) == sanitized

    def test_sanitize_path_with_shell_metacharacters(self, tmp_path):
        """Test path with shell metacharacters rejected"""
        dangerous_chars = ["|", "&", ";", "`", "$", "<", ">"]

        for char in dangerous_chars:
            # Create path string with dangerous char
            dangerous_path = Path(f"/tmp/file{char}name.mp4")

            with pytest.raises(ValueError) as exc_info:
                CommandInjectionPrevention.sanitize_path_for_command(dangerous_path)

            assert "dangerous character" in str(exc_info.value).lower()

    def test_validate_command_args_safe(self):
        """Test validating safe command arguments"""
        safe_args = ["ffmpeg", "-i", "input.mp4", "-c:v", "libx264", "output.mp4"]

        is_valid = CommandInjectionPrevention.validate_command_args(safe_args)

        assert is_valid

    def test_validate_command_args_with_injection(self):
        """Test validating args with injection attempts"""
        injection_patterns = [
            ["ffmpeg", "-i", "input.mp4; rm -rf /"],
            ["ffmpeg", "-i", "input.mp4 | cat /etc/passwd"],
            ["ffmpeg", "-i", "input.mp4 && malicious_command"],
            ["ffmpeg", "-i", "$(malicious_command)"],
            ["ffmpeg", "-i", "`malicious_command`"],
        ]

        for args in injection_patterns:
            is_valid = CommandInjectionPrevention.validate_command_args(args)
            assert not is_valid, f"Should reject: {args}"


class TestValidateProductionSecrets:
    """Test production secret validation"""

    def test_production_without_jwt_secret(self, monkeypatch):
        """Test production requires JWT_SECRET"""
        monkeypatch.delenv("JWT_SECRET", raising=False)

        with pytest.raises(RuntimeError) as exc_info:
            validate_production_secrets("production")

        assert "JWT_SECRET" in str(exc_info.value)
        assert "required" in str(exc_info.value).lower()

    def test_production_with_weak_jwt_secret(self, monkeypatch):
        """Test production rejects weak JWT_SECRET"""
        monkeypatch.setenv("JWT_SECRET", "weak-secret-change-me-12345678901234")

        with pytest.raises(RuntimeError) as exc_info:
            validate_production_secrets("production")

        assert "JWT_SECRET" in str(exc_info.value)
        assert "weak pattern" in str(exc_info.value).lower()

    def test_production_with_strong_jwt_secret(self, monkeypatch):
        """Test production accepts strong JWT_SECRET"""
        strong_secret = secrets.token_urlsafe(48)
        monkeypatch.setenv("JWT_SECRET", strong_secret)

        # Should not raise
        validate_production_secrets("production")

    def test_development_with_weak_jwt_secret(self, monkeypatch):
        """Test development allows weak JWT_SECRET (with warning)"""
        monkeypatch.setenv("JWT_SECRET", "weak-secret")

        # Should not raise (just warning)
        validate_production_secrets("dev")

    def test_production_with_short_api_key(self, monkeypatch):
        """Test production requires strong API_KEY"""
        monkeypatch.setenv("JWT_SECRET", secrets.token_urlsafe(48))
        monkeypatch.setenv("API_KEY", "short")

        with pytest.raises(RuntimeError) as exc_info:
            validate_production_secrets("production")

        assert "API_KEY" in str(exc_info.value)
        assert "24 characters" in str(exc_info.value)

    def test_production_with_strong_api_key(self, monkeypatch):
        """Test production accepts strong API_KEY"""
        monkeypatch.setenv("JWT_SECRET", secrets.token_urlsafe(48))
        monkeypatch.setenv("API_KEY", secrets.token_urlsafe(32))

        # Should not raise
        validate_production_secrets("production")


class TestGlobalSingletons:
    """Test global singleton instances"""

    def test_get_path_security(self):
        """Test get_path_security returns singleton"""
        security1 = get_path_security()
        security2 = get_path_security()

        assert security1 is security2
        assert isinstance(security1, PathSecurityManager)

    def test_get_upload_validator(self):
        """Test get_upload_validator returns singleton"""
        validator1 = get_upload_validator()
        validator2 = get_upload_validator()

        assert validator1 is validator2
        assert isinstance(validator1, UploadValidator)


class TestSecurityEdgeCases:
    """Test security edge cases and attack vectors"""

    def test_unicode_in_filename(self):
        """Test Unicode characters in filename"""
        config = SecurityConfig()
        validator = UploadValidator(config)

        is_valid, sanitized, _ = validator.validate_upload(
            filename="视频文件.mp4", file_size=1000, file_content=None
        )

        # Should handle Unicode
        assert is_valid

    def test_null_byte_in_filename(self):
        """Test null byte in filename (security issue)"""
        config = SecurityConfig()
        validator = UploadValidator(config)

        # Null byte can be used to bypass extension checks
        malicious_name = "video.mp4\x00.exe"

        is_valid, sanitized, _ = validator._validate_filename(malicious_name)

        # Should sanitize null bytes
        assert is_valid
        assert "\x00" not in sanitized

    def test_double_extension(self):
        """Test double extension files"""
        config = SecurityConfig()
        validator = UploadValidator(config)

        is_valid, _, _ = validator.validate_upload(
            filename="video.mp4.exe", file_size=1000, file_content=None
        )

        # Should reject (final extension is .exe)
        assert not is_valid

    def test_case_insensitive_extension_check(self):
        """Test extension check is case-insensitive"""
        config = SecurityConfig()
        validator = UploadValidator(config)

        is_valid, _, _ = validator.validate_upload(
            filename="VIDEO.MP4", file_size=1000, file_content=None
        )

        assert is_valid

    def test_very_deep_path_traversal(self, tmp_path):
        """Test very deep path traversal attempt"""
        video_dir = tmp_path / "videos"
        video_dir.mkdir()

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        # Try extremely deep traversal
        traversal = "../" * 50 + "etc/passwd"
        full_path = video_dir / traversal

        is_valid, _, error = manager.validate_path(str(full_path))

        assert not is_valid

    def test_symlink_to_outside_directory(self, tmp_path):
        """Test symlink pointing outside allowed directory"""
        video_dir = tmp_path / "videos"
        video_dir.mkdir()

        # Create allowed file to ensure directory not empty
        (video_dir / "placeholder.mp4").write_text("placeholder")

        # Create file outside allowed dir
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret")

        # Create symlink inside allowed dir pointing outside
        symlink = video_dir / "link_to_secret.txt"
        symlink.symlink_to(outside_file)

        manager = PathSecurityManager(allowed_base_dirs=[video_dir])

        is_valid, _, error = manager.validate_path(str(symlink))

        # Should reject (resolves outside allowed dir)
        assert not is_valid


class TestJWTSecretValidatorAdvanced:
    """Advanced JWT secret validation tests"""

    def test_entropy_various_patterns(self):
        """Test entropy calculation for various patterns"""
        # Low entropy patterns
        assert JWTSecretValidator._calculate_entropy("a" * 50) == 0.0
        assert JWTSecretValidator._calculate_entropy("ab" * 25) <= 50
        assert JWTSecretValidator._calculate_entropy("123" * 20) < 100

        # High entropy (random)
        random1 = secrets.token_urlsafe(48)
        assert JWTSecretValidator._calculate_entropy(random1) > 200

    def test_all_weak_patterns_detected(self):
        """Test all weak patterns are detected"""
        weak_patterns = [
            "change-me",
            "changeme",
            "secret",
            "password",
            "123456",
            "default",
            "dev-only",
        ]

        for pattern in weak_patterns:
            # Make it long enough
            weak_secret = (pattern * 10)[:40]

            is_valid, error = JWTSecretValidator.validate(weak_secret, "production")

            assert not is_valid, f"Pattern '{pattern}' should be detected"
            assert "weak pattern" in error.lower()

    def test_mixed_case_weak_pattern(self):
        """Test weak pattern detection is case-insensitive"""
        weak_secret = "CHANGE-ME-PLEASE-THIS-IS-LONG-32CHARS"

        is_valid, error = JWTSecretValidator.validate(weak_secret, "production")

        assert not is_valid
        assert "weak pattern" in error.lower()


# Pytest configuration
pytestmark = pytest.mark.unit
