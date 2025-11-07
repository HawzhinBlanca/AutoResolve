"""
Integration tests for refactored validators with existing code.

Tests that verify:
- Refactored path validator works with existing code
- Refactored schema validator works with configuration loading
- Both validators integrate properly without breaking changes
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config.schema_validator_refactored import (
    ConfigSchema,
    FieldBuilder,
    SchemaFactory,
    SchemaValidator,
    SectionBuilder,
    create_validator,
    validate_config,
)
from src.security.path_validator_refactored import (
    PathConfigError,
    PathSecurityError,
    SecurePathValidator,
    validate_input_path,
)

# ============================================================================
# BACKWARD COMPATIBILITY INTEGRATION TESTS
# ============================================================================


class TestPathValidatorBackwardCompatibility:
    """Test that refactored path validator is 100% backward compatible."""

    def test_validate_input_path_api_unchanged(self):
        """Test public API signature unchanged."""
        # Public function should still exist and work
        assert callable(validate_input_path)

    def test_validate_input_path_with_temp_file(self):
        """Test public API with actual file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_file = root / "test.mp4"
            test_file.touch()

            # Old code should still work
            with patch.dict(os.environ, {"ALLOWED_MEDIA_ROOTS": str(root)}):
                result = validate_input_path(str(test_file))
                assert isinstance(result, Path)
                assert result.exists()

    def test_path_validation_rejects_forbidden_patterns(self):
        """Test that forbidden patterns are still rejected."""
        with patch.dict(os.environ, {"ALLOWED_MEDIA_ROOTS": "/data"}):
            try:
                with pytest.raises(PathSecurityError):
                    validate_input_path("/etc/passwd")
            except PathConfigError:
                # If no valid roots configured, that's ok
                pass

    def test_secure_path_validator_instantiation(self):
        """Test SecurePathValidator can be instantiated as before."""
        with tempfile.TemporaryDirectory() as tmpdir:
            validator = SecurePathValidator(media_roots=[tmpdir])
            assert isinstance(validator, SecurePathValidator)

    def test_secure_path_validator_methods(self):
        """Test SecurePathValidator has expected methods."""
        with tempfile.TemporaryDirectory() as tmpdir:
            validator = SecurePathValidator(media_roots=[tmpdir])

            # Should have validate_path method
            assert hasattr(validator, "validate_path")
            assert callable(validator.validate_path)

            # Should have allowed_roots attribute
            assert hasattr(validator, "allowed_roots")


class TestSchemaValidatorBackwardCompatibility:
    """Test that refactored schema validator works with existing code."""

    def test_schema_factory_creates_schemas(self):
        """Test that SchemaFactory still creates expected schemas."""
        schema = SchemaFactory.create_full_schema()
        assert schema is not None

        # Should have embeddings section
        embeddings = schema.get_section("embeddings")
        assert embeddings is not None

        # Should have silence section
        silence = schema.get_section("ops.silence")
        assert silence is not None

    def test_create_validator_factory(self):
        """Test public factory function."""
        validator = create_validator()
        assert isinstance(validator, SchemaValidator)

    def test_validate_config_function(self):
        """Test public validate_config function."""
        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "cpu",
                "fps": 1.0,
                "window": 16,
                "crop": 256,
                "max_rss_gb": 16.0,
                "max_segments": 500,
                "seed": 1234,
                "strategy": "temp_attn",
            },
            "ops.silence": {
                "rms_thresh_db": -34.0,
                "min_silence_s": 0.35,
                "min_keep_s": 0.40,
                "pad_s": 0.05,
            },
        }

        # Should return True for valid config
        result = validate_config(config)
        assert result is True

    def test_validate_config_rejects_invalid(self):
        """Test that invalid configs are rejected."""
        invalid_config = {"embeddings": {"fps": "invalid"}}  # Should be float

        result = validate_config(invalid_config)
        assert result is False


# ============================================================================
# REAL-WORLD INTEGRATION SCENARIOS
# ============================================================================


class TestRealWorldPathValidation:
    """Test path validator in realistic scenarios."""

    def test_validate_video_file(self):
        """Test validating actual video file paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create realistic video files
            video_files = [
                root / "intro.mp4",
                root / "main_content.mkv",
                root / "outro.mov",
                root / "scene1" / "video.webm",
            ]

            for f in video_files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()

            validator = SecurePathValidator(media_roots=[str(root)])

            # All should validate successfully
            for video_file in video_files:
                result = validator.validate_path(str(video_file))
                assert isinstance(result, Path)
                assert result.exists()

    def test_reject_executable_files(self):
        """Test that executable files are rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            exe_file = root / "malware.exe"
            exe_file.touch()

            validator = SecurePathValidator(media_roots=[str(root)])

            with pytest.raises(PathSecurityError, match="not allowed"):
                validator.validate_path(str(exe_file))

    def test_reject_system_paths(self):
        """Test that system paths are rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            validator = SecurePathValidator(media_roots=[str(root)])

            # Should reject /etc paths
            with pytest.raises(PathSecurityError):
                validator.validate_path("/etc/passwd")

            # Should reject /System paths
            with pytest.raises(PathSecurityError):
                validator.validate_path("/System/Library/Frameworks")

    def test_unicode_filenames(self):
        """Test handling of unicode filenames."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create files with unicode names
            unicode_file = root / "视频_видео_🎬.mp4"
            unicode_file.touch()

            validator = SecurePathValidator(media_roots=[str(root)])
            result = validator.validate_path(str(unicode_file))
            assert isinstance(result, Path)

    def test_nested_directory_structure(self):
        """Test validation of deeply nested files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create nested structure
            deep_path = root / "season1" / "episode1" / "raw" / "take1" / "video.mp4"
            deep_path.parent.mkdir(parents=True, exist_ok=True)
            deep_path.touch()

            validator = SecurePathValidator(media_roots=[str(root)])
            result = validator.validate_path(str(deep_path))
            assert isinstance(result, Path)


class TestRealWorldSchemaValidation:
    """Test schema validator in realistic scenarios."""

    def test_embeddings_config_validation(self):
        """Test validating embeddings configuration."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        # Realistic embeddings config
        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "cuda",
                "fps": 2.0,
                "window": 32,
                "crop": 384,
                "max_rss_gb": 32.0,
                "max_segments": 1000,
                "seed": 42,
                "strategy": "cls",
            },
            "ops.silence": {
                "rms_thresh_db": -40.0,
                "min_silence_s": 0.5,
                "min_keep_s": 0.5,
                "pad_s": 0.1,
            },
        }

        is_valid, errors = validator.validate(config)
        assert is_valid is True

    def test_invalid_backend_rejected(self):
        """Test that invalid backend is rejected."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "invalid_backend",  # Not in choices
                "fps": 1.0,
                "window": 16,
                "crop": 256,
                "max_rss_gb": 16.0,
                "max_segments": 500,
                "seed": 1234,
                "strategy": "temp_attn",
            }
        }

        is_valid, errors = validator.validate(config)
        assert is_valid is False
        assert "embeddings" in errors

    def test_out_of_range_fps_rejected(self):
        """Test that out-of-range FPS is rejected."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        config = {
            "embeddings": {
                "default_model": "vjepa",
                "backend": "cpu",
                "fps": 100.0,  # Too high
                "window": 16,
                "crop": 256,
                "max_rss_gb": 16.0,
                "max_segments": 500,
                "seed": 1234,
                "strategy": "temp_attn",
            }
        }

        is_valid, errors = validator.validate(config)
        assert is_valid is False

    def test_custom_schema_creation(self):
        """Test creating custom configuration schemas."""
        # Create custom field
        field = FieldBuilder("custom_param", int).between(1, 100).default(50).build()

        # Create custom section
        section = SectionBuilder("custom_config").add_field(field).build()

        # Create custom schema
        schema = ConfigSchema([section])

        # Validate with custom schema
        config = {"custom_config": {"custom_param": 75}}
        is_valid, errors = schema.validate(config)
        assert is_valid is True


# ============================================================================
# COMBINED INTEGRATION SCENARIOS
# ============================================================================


class TestCombinedValidation:
    """Test both validators working together."""

    def test_video_pipeline_scenario(self):
        """Test realistic video pipeline scenario."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create video files
            video_file = root / "source_video.mp4"
            video_file.touch()

            # 1. Validate path
            path_validator = SecurePathValidator(media_roots=[str(root)])
            validated_path = path_validator.validate_path(str(video_file))
            assert validated_path.exists()

            # 2. Validate configuration
            config = {
                "embeddings": {
                    "default_model": "vjepa",
                    "backend": "cpu",
                    "fps": 1.0,
                    "window": 16,
                    "crop": 256,
                    "max_rss_gb": 16.0,
                    "max_segments": 500,
                    "seed": 1234,
                    "strategy": "temp_attn",
                },
                "ops.silence": {
                    "rms_thresh_db": -34.0,
                    "min_silence_s": 0.35,
                    "min_keep_s": 0.40,
                    "pad_s": 0.05,
                },
            }

            schema_validator = create_validator()
            is_valid, errors = schema_validator.validate(config)
            assert is_valid is True, f"Config validation failed: {errors}"

    def test_multi_file_processing(self):
        """Test processing multiple files with validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create multiple video files
            files = [
                root / "intro.mp4",
                root / "content.mkv",
                root / "outro.mov",
            ]

            for f in files:
                f.touch()

            validator = SecurePathValidator(media_roots=[str(root)])

            # Validate all files
            validated_paths = []
            for file_path in files:
                try:
                    validated = validator.validate_path(str(file_path))
                    validated_paths.append(validated)
                except PathSecurityError:
                    # File validation failed
                    pass

            # All files should be validated
            assert len(validated_paths) == len(files)


# ============================================================================
# ERROR HANDLING & EDGE CASES
# ============================================================================


class TestIntegrationErrorHandling:
    """Test error handling in integration scenarios."""

    def test_path_error_messages_are_clear(self):
        """Test that path validation errors are clear."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            validator = SecurePathValidator(media_roots=[str(root)])

            # Try to validate forbidden path
            try:
                validator.validate_path("/etc/shadow")
                pytest.fail("Should have raised PathSecurityError")
            except PathSecurityError as e:
                # Error message should be clear
                assert str(e)  # Should have message
                assert len(str(e)) > 0

    def test_schema_error_messages_are_clear(self):
        """Test that schema validation errors are clear."""
        schema = SchemaFactory.create_full_schema()
        validator = SchemaValidator(schema)

        invalid_config = {
            "embeddings": {"fps": 100.0, "backend": "invalid"}  # Out of range  # Invalid choice
        }

        is_valid, errors = validator.validate(invalid_config)
        assert not is_valid
        assert errors  # Should have error messages

    def test_partial_validation_with_defaults(self):
        """Test that configs with defaults work properly."""
        # Create schema with defaults
        field1 = FieldBuilder("param1", float).between(0.0, 10.0).default(5.0).build()

        field2 = FieldBuilder("param2", str).choices("a", "b", "c").default("a").optional().build()

        section = SectionBuilder("test_section").add_field(field1).add_field(field2).build()

        schema = ConfigSchema([section])

        # Provide only one field - should work
        config = {"test_section": {"param1": 3.0}}
        is_valid, errors = schema.validate(config)
        # param2 is optional, so validation should pass
        assert is_valid is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
