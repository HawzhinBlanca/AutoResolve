"""
Comprehensive unit tests for path validation
Tests PathValidator class and convenience functions
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.security.path_validator import (
    ALLOWED_EXTENSIONS,
    PathSecurityError,
    PathValidator,
    sanitize_filename,
    validate_input_path,
    validate_output_path,
)


@pytest.fixture
def temp_media_dir():
    """Create temporary media directory for testing"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test media files
        test_video = Path(tmpdir) / "test.mp4"
        test_video.write_text("fake video content")

        test_audio = Path(tmpdir) / "test.mp3"
        test_audio.write_text("fake audio content")

        invalid_file = Path(tmpdir) / "test.txt"
        invalid_file.write_text("text file")

        yield tmpdir


class TestPathValidator:
    """Test PathValidator class"""

    def test_init_with_custom_roots(self, temp_media_dir):
        """Test initialization with custom media roots"""
        validator = PathValidator(media_roots=[temp_media_dir])
        assert len(validator.allowed_roots) == 1
        assert Path(temp_media_dir).resolve() in validator.allowed_roots

    def test_init_with_env_variable(self, temp_media_dir, monkeypatch):
        """Test initialization from environment variable"""
        monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", temp_media_dir)
        validator = PathValidator()
        assert Path(temp_media_dir).resolve() in validator.allowed_roots

    def test_validate_path_success(self, temp_media_dir):
        """Test successful path validation"""
        validator = PathValidator(media_roots=[temp_media_dir])
        test_file = Path(temp_media_dir) / "test.mp4"

        validated = validator.validate_path(str(test_file))
        assert validated == test_file.resolve()

    def test_validate_path_outside_roots(self, temp_media_dir, tmp_path):
        """Test rejection of path outside allowed roots"""
        validator = PathValidator(media_roots=[temp_media_dir])
        outside_file = tmp_path / "outside.mp4"
        outside_file.write_text("fake video content")

        # Try to access file outside allowed roots
        with pytest.raises(PathSecurityError) as exc_info:
            validator.validate_path(str(outside_file))
        assert "Access denied" in str(exc_info.value) or "outside" in str(exc_info.value).lower()

    def test_validate_path_nonexistent(self, temp_media_dir):
        """Test rejection of non-existent file"""
        validator = PathValidator(media_roots=[temp_media_dir])
        nonexistent = Path(temp_media_dir) / "nonexistent.mp4"

        with pytest.raises(FileNotFoundError):
            validator.validate_path(str(nonexistent))

    def test_validate_path_directory(self, temp_media_dir):
        """Test rejection of directory paths"""
        validator = PathValidator(media_roots=[temp_media_dir])

        with pytest.raises(PathSecurityError) as exc_info:
            validator.validate_path(temp_media_dir)
        assert "Not a regular file" in str(exc_info.value)

    def test_validate_path_invalid_extension(self, temp_media_dir):
        """Test rejection of invalid file extensions"""
        validator = PathValidator(media_roots=[temp_media_dir])
        invalid_file = Path(temp_media_dir) / "test.txt"

        with pytest.raises(PathSecurityError) as exc_info:
            validator.validate_path(str(invalid_file))
        assert "File type not allowed" in str(exc_info.value)

    def test_validate_path_traversal_attempt(self, temp_media_dir):
        """Test rejection of path traversal attempts"""
        validator = PathValidator(media_roots=[temp_media_dir])

        # Various path traversal attempts
        traversal_attempts = [
            "../../../etc/passwd",
            "../../outside/file.mp4",
            "./../../../etc/passwd",
        ]

        for attempt in traversal_attempts:
            with pytest.raises((PathSecurityError, FileNotFoundError)):
                # May fail at different stages depending on path resolution
                validator.validate_path(attempt)

    def test_validate_output_path_success(self, temp_media_dir):
        """Test successful output path validation"""
        validator = PathValidator(media_roots=[temp_media_dir])
        output_file = Path(temp_media_dir) / "output.mp4"

        validated = validator.validate_output_path(str(output_file))
        assert validated == output_file.resolve()

    def test_validate_output_path_creates_dirs(self, temp_media_dir):
        """Test that output path validation creates parent directories"""
        validator = PathValidator(media_roots=[temp_media_dir])
        nested_output = Path(temp_media_dir) / "subdir" / "output.mp4"

        validated = validator.validate_output_path(str(nested_output), create_dirs=True)
        assert validated.parent.exists()
        assert validated == nested_output.resolve()

    def test_validate_output_path_no_create_dirs(self, temp_media_dir):
        """Test output path validation without creating directories"""
        validator = PathValidator(media_roots=[temp_media_dir])
        nested_output = Path(temp_media_dir) / "nonexistent" / "output.mp4"

        with pytest.raises(PathSecurityError) as exc_info:
            validator.validate_output_path(str(nested_output), create_dirs=False)
        assert "Parent directory does not exist" in str(exc_info.value)

    def test_validate_output_path_forbidden_patterns(self, temp_media_dir):
        """Test rejection of forbidden path patterns in output"""
        validator = PathValidator(media_roots=[temp_media_dir])

        # These should be rejected due to forbidden patterns
        forbidden_paths = [
            str(Path(temp_media_dir) / ".." / "outside.mp4"),
            "/etc/shadow",
            "/usr/bin/malicious",
        ]

        for forbidden in forbidden_paths:
            with pytest.raises(PathSecurityError):
                validator.validate_output_path(forbidden)

    def test_sanitize_filename_basic(self):
        """Test basic filename sanitization"""
        validator = PathValidator(media_roots=["/tmp"])

        # Test dangerous characters removal
        dangerous_name = 'test<>:"|?*.mp4'
        sanitized = validator.sanitize_filename(dangerous_name)
        assert "<" not in sanitized
        assert ">" not in sanitized
        assert ":" not in sanitized
        assert "|" not in sanitized
        assert "?" not in sanitized
        assert "*" not in sanitized

    def test_sanitize_filename_path_separators(self):
        """Test removal of path separators"""
        validator = PathValidator(media_roots=["/tmp"])

        dangerous_name = "../../etc/passwd"
        sanitized = validator.sanitize_filename(dangerous_name)
        assert "/" not in sanitized
        assert "\\" not in sanitized
        assert ".." not in sanitized

    def test_sanitize_filename_length_limit(self):
        """Test filename length limiting"""
        validator = PathValidator(media_roots=["/tmp"])

        long_name = "a" * 300 + ".mp4"
        sanitized = validator.sanitize_filename(long_name, max_length=255)
        assert len(sanitized) <= 255
        assert sanitized.endswith(".mp4")  # Extension preserved

    def test_sanitize_filename_empty(self):
        """Test sanitization of empty filename"""
        validator = PathValidator(media_roots=["/tmp"])

        # Updated to match improved implementation
        assert validator.sanitize_filename("") == "unnamed_file"
        assert validator.sanitize_filename("   ") == "unnamed_file"

    def test_sanitize_filename_dots_and_spaces(self):
        """Test removal of leading/trailing dots and spaces"""
        validator = PathValidator(media_roots=["/tmp"])

        # Updated: ".." is now sanitized to "_" for security (prevents parent directory references)
        assert validator.sanitize_filename("...test.mp4  ") == "_.test.mp4"
        assert validator.sanitize_filename("  test.mp4...") == "test.mp4_"


class TestConvenienceFunctions:
    """Test convenience functions"""

    def test_validate_input_path_convenience(self, temp_media_dir, monkeypatch):
        """Test validate_input_path convenience function"""
        monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", temp_media_dir)
        test_file = Path(temp_media_dir) / "test.mp4"

        # Reset global validator
        import src.security.path_validator as pv

        pv._validator = None

        validated = validate_input_path(str(test_file))
        assert validated == test_file.resolve()

    def test_validate_output_path_convenience(self, temp_media_dir, monkeypatch):
        """Test validate_output_path convenience function"""
        monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", temp_media_dir)
        output_file = Path(temp_media_dir) / "output.mp4"

        # Reset global validator
        import src.security.path_validator as pv

        pv._validator = None

        validated = validate_output_path(str(output_file))
        assert validated == output_file.resolve()

    def test_sanitize_filename_convenience(self):
        """Test sanitize_filename convenience function"""
        dangerous_name = 'test<>:"|?*.mp4'
        sanitized = sanitize_filename(dangerous_name)
        assert "<" not in sanitized


class TestSecurityScenarios:
    """Test real-world security scenarios"""

    def test_symlink_handling(self, temp_media_dir):
        """Test handling of symbolic links"""
        validator = PathValidator(media_roots=[temp_media_dir])

        # Create a symlink
        source = Path(temp_media_dir) / "test.mp4"
        link = Path(temp_media_dir) / "link.mp4"

        if hasattr(os, "symlink"):  # Unix-like systems
            try:
                os.symlink(source, link)
                # Should resolve the symlink
                validated = validator.validate_path(str(link))
                assert validated.resolve() == source.resolve()
            except OSError:
                pytest.skip("Cannot create symlinks on this system")

    def test_relative_path_resolution(self, temp_media_dir):
        """Test that relative paths are resolved correctly"""
        validator = PathValidator(media_roots=[temp_media_dir])

        # Create a test file
        test_file = Path(temp_media_dir) / "subdir" / "test.mp4"
        test_file.parent.mkdir(exist_ok=True)
        test_file.write_text("fake")

        # Use relative path with ..
        relative_path = str(test_file.parent / ".." / "subdir" / "test.mp4")
        validated = validator.validate_path(relative_path)

        # Should resolve to absolute path
        assert validated.is_absolute()
        assert validated == test_file.resolve()

    def test_multiple_extensions_attack(self, temp_media_dir):
        """Test handling of files with multiple extensions"""
        validator = PathValidator(media_roots=[temp_media_dir])

        # Create file with multiple extensions
        test_file = Path(temp_media_dir) / "test.mp4.txt"
        test_file.write_text("fake")

        # Should be rejected because final extension is .txt
        with pytest.raises(PathSecurityError):
            validator.validate_path(str(test_file))
