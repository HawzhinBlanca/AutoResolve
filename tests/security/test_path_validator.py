"""Focused unit tests for src/security/path_validator.py."""

import errno
import os
import tempfile
from pathlib import Path

import pytest

from src.security.path_validator import (
    PathConfigurationError,
    PathSecurityError,
    PathValidator,
    PathValidatorConfig,
    get_validator,
    reset_validator,
)


@pytest.fixture(autouse=True)
def reset_global_validator():
    """Ensure singleton validator state does not leak across tests."""
    reset_validator()
    yield
    reset_validator()


def test_dev_defaults_include_autoresolve_directories(tmp_path, monkeypatch):
    """When no explicit roots are provided in dev, defaults are derived from base dir."""
    monkeypatch.delenv("ALLOWED_MEDIA_ROOTS", raising=False)
    monkeypatch.setenv("AUTORESOLVE_ENV", "dev")
    monkeypatch.setenv("AUTORESOLVE_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "sys_tmp"))

    validator = PathValidator()

    expected_roots = {
        (tmp_path / "uploads").resolve(),
        (tmp_path / "videos").resolve(),
        (tmp_path / "media").resolve(),
        (tmp_path / "tests" / "fixtures").resolve(),
        (tmp_path / "assets").resolve(),
        (tmp_path / "sys_tmp").resolve(),
    }

    allowed = set(validator.get_allowed_roots())
    assert expected_roots <= allowed
    assert validator.strict_mode is False
    for path in expected_roots:
        assert path.exists()


def test_path_validator_config_normalizes_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = PathValidatorConfig(media_roots=["videos"], base_dir="base")

    assert config.media_roots == [tmp_path.joinpath("videos").resolve()]
    assert config.base_dir == tmp_path.joinpath("base").resolve()


def test_strict_production_invalid_root_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTORESOLVE_ENV", "production")
    protected = tmp_path / "protected"
    protected.mkdir()

    monkeypatch.setattr(os, "access", lambda *_args, **_kwargs: False)

    with pytest.raises(PathConfigurationError):
        PathValidator(media_roots=[str(protected)])


def test_env_variable_configuration(tmp_path, monkeypatch):
    root_one = tmp_path / "root1"
    root_two = tmp_path / "root2"
    root_one.mkdir()
    root_two.mkdir()

    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", f"{root_one},{root_two}")
    validator = PathValidator(strict_mode=True)

    resolved_roots = {root.resolve() for root in validator.allowed_roots}
    assert root_one.resolve() in resolved_roots
    assert root_two.resolve() in resolved_roots


def test_empty_env_roots_raise_configuration_error(monkeypatch):
    monkeypatch.setenv("AUTORESOLVE_ENV", "production")
    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", "   ")

    with pytest.raises(PathConfigurationError):
        PathValidator(strict_mode=True)


def test_validate_path_accepts_allowed_media_file(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    clip = media_root / "clip.mp4"
    clip.write_bytes(b"data")

    validator = PathValidator(media_roots=[str(media_root)])

    validated = validator.validate_path(str(clip))
    assert validated == clip.resolve()


def test_validate_path_input_validation(tmp_path):
    validator = PathValidator(media_roots=[str(tmp_path)])

    with pytest.raises(ValueError):
        validator.validate_path("")

    with pytest.raises(ValueError):
        validator.validate_path(123)  # type: ignore[arg-type]

    with pytest.raises(PathSecurityError):
        validator.validate_path("a" * 4100)

    with pytest.raises(PathSecurityError):
        validator.validate_path("bad\0name")


def test_validate_path_rejects_disallowed_extension(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    script = media_root / "script.sh"
    script.write_text("echo hacking")

    validator = PathValidator(media_roots=[str(media_root)])

    with pytest.raises(PathSecurityError):
        validator.validate_path(str(script))


def test_validate_path_blocks_outside_root(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    allowed = media_root / "clip.mp4"
    allowed.write_bytes(b"data")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"data")

    validator = PathValidator(media_roots=[str(media_root)])

    # Allowed file succeeds
    assert validator.is_path_allowed(allowed) is True

    # Outside file is rejected
    assert validator.is_path_allowed(outside) is False
    with pytest.raises(PathSecurityError):
        validator.validate_path(str(outside))


def test_validate_path_non_regular_file(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()
    nested_dir = media_root / "dir"
    nested_dir.mkdir()

    validator = PathValidator(media_roots=[str(media_root)])

    with pytest.raises(PathSecurityError):
        validator.validate_path(str(nested_dir))


def test_validate_path_deep_traversal(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()

    current = media_root
    for i in range(25):
        current = current / f"dir{i}"
        current.mkdir()

    file_path = current / "clip.mp4"
    file_path.write_text("data")

    validator = PathValidator(media_roots=[str(media_root)])

    with pytest.raises(PathSecurityError):
        validator.validate_path(str(file_path))


def test_validate_path_deep_traversal(tmp_path):
    media_root = tmp_path / "media"
    media_root.mkdir()

    current = media_root
    for i in range(25):
        current = current / f"dir{i}"
        current.mkdir()

    file_path = current / "clip.mp4"
    file_path.write_text("data")

    validator = PathValidator(media_roots=[str(media_root)])

    with pytest.raises(PathSecurityError):
        validator.validate_path(str(file_path))


def test_path_validator_lenient_missing_root(monkeypatch, tmp_path):
    missing = tmp_path / "missing"

    def failing_mkdir(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", str(missing))
    monkeypatch.setattr(Path, "mkdir", failing_mkdir, raising=False)

    validator = PathValidator(strict_mode=False)

    assert missing.resolve() in validator.allowed_roots


def test_path_validator_strict_missing_root_raises(monkeypatch, tmp_path):
    missing = tmp_path / "missing"

    def failing_mkdir(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setenv("AUTORESOLVE_ENV", "production")
    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", str(missing))
    monkeypatch.setattr(Path, "mkdir", failing_mkdir, raising=False)

    with pytest.raises(PathConfigurationError):
        PathValidator(strict_mode=True)


def test_path_validator_lenient_non_readable(monkeypatch, tmp_path):
    target = tmp_path / "root"
    target.mkdir()

    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", str(target))
    monkeypatch.setattr(os, "access", lambda *_: False)

    validator = PathValidator(strict_mode=False)
    assert validator.allowed_roots == []


def test_path_validator_forbidden_root_warning(monkeypatch, tmp_path):
    safe_root = tmp_path / "safe"
    forbidden_root = tmp_path / "System"
    safe_root.mkdir()
    forbidden_root.mkdir()

    monkeypatch.setenv("ALLOWED_MEDIA_ROOTS", f"{forbidden_root},{safe_root}")
    validator = PathValidator(strict_mode=False)

    resolved = {root.resolve() for root in validator.allowed_roots}
    assert safe_root.resolve() in resolved
    assert forbidden_root.resolve() not in resolved


def test_path_validator_default_roots_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("ALLOWED_MEDIA_ROOTS", raising=False)
    monkeypatch.delenv("AUTORESOLVE_BASE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    validator = PathValidator(strict_mode=False)

    expected = tmp_path / "uploads"
    assert expected.resolve() in {path.resolve() for path in validator.allowed_roots}


def test_validate_path_forbidden_pattern_detection(tmp_path):
    root = tmp_path / "media"
    system_dir = root / "System"
    system_dir.mkdir(parents=True)
    target = system_dir / "clip.mp4"
    target.write_text("data")

    validator = PathValidator(media_roots=[str(root)])

    with pytest.raises(PathSecurityError):
        validator.validate_path(str(target))


def test_validate_path_relative_to_fallback(monkeypatch, tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    file_path = root / "clip.mp4"
    file_path.write_text("data")

    validator = PathValidator(media_roots=[str(root)])

    original_is_relative_to = getattr(Path, "is_relative_to", None)

    def fake_is_relative_to(self, other):
        raise AttributeError("not available")

    monkeypatch.setattr(Path, "is_relative_to", fake_is_relative_to, raising=False)

    try:
        assert validator.validate_path(str(file_path)) == file_path.resolve()
    finally:
        if original_is_relative_to:
            monkeypatch.setattr(Path, "is_relative_to", original_is_relative_to, raising=False)


@pytest.mark.parametrize(
    "errno_code,expected",
    [
        (errno.ELOOP, PathSecurityError),
        (errno.ENOENT, FileNotFoundError),
        (errno.EACCES, PathSecurityError),
    ],
)
def test_validate_path_oserror_mapping(monkeypatch, tmp_path, errno_code, expected):
    root = tmp_path / "media"
    root.mkdir()
    file_path = root / "clip.mp4"

    validator = PathValidator(media_roots=[str(root)])

    def fake_open(*_args, **_kwargs):
        raise OSError(errno_code, "error")

    monkeypatch.setattr("src.security.path_validator.os.open", fake_open)

    with pytest.raises(expected):
        validator.validate_path(str(file_path))


def test_validate_output_path_creates_parents_and_respects_overwrite(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    existing = root / "export.mp4"
    existing.write_bytes(b"content")

    validator = PathValidator(media_roots=[str(root)])

    with pytest.raises(FileExistsError):
        validator.validate_output_path(str(existing), allow_overwrite=False)

    destination = root / "exports" / "nested" / "final.mp4"
    result = validator.validate_output_path(str(destination), create_dirs=True)

    assert result == destination.resolve()
    assert destination.parent.exists()


def test_validate_output_path_requires_parent_when_create_dirs_disabled(tmp_path):
    root = tmp_path / "media"
    root.mkdir()

    target = root / "missing" / "clip.mp4"
    validator = PathValidator(media_roots=[str(root)])

    with pytest.raises(PathSecurityError):
        validator.validate_output_path(str(target), create_dirs=False)


def test_validate_output_path_allows_overwrite(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    existing = root / "exists.mp4"
    existing.write_text("content")

    validator = PathValidator(media_roots=[str(root)])

    result = validator.validate_output_path(str(existing), allow_overwrite=True)
    assert result == existing.resolve()


def test_validate_output_path_parent_not_writable(monkeypatch, tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    destination = root / "exports" / "video.mp4"

    validator = PathValidator(media_roots=[str(root)])
    monkeypatch.setattr(os, "access", lambda path, mode: path != destination.parent)

    with pytest.raises(PathSecurityError):
        validator.validate_output_path(str(destination), create_dirs=True)


def test_validate_output_path_directory_creation_failure(monkeypatch, tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    destination = root / "exports" / "video.mp4"

    def failing_mkdir(self, *args, **kwargs):
        raise PermissionError("denied")

    validator = PathValidator(media_roots=[str(root)])
    monkeypatch.setattr(Path, "mkdir", failing_mkdir, raising=False)

    with pytest.raises(PathSecurityError):
        validator.validate_output_path(str(destination), create_dirs=True)


def test_validate_output_path_long_filename(monkeypatch, tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    long_name = "a" * 4100 + ".mp4"

    validator = PathValidator(media_roots=[str(root)])

    with pytest.raises(PathSecurityError):
        validator.validate_output_path(str(root / long_name))


def test_validate_output_path_forbidden_pattern(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    forbidden = root / "System" / "clip.mp4"

    validator = PathValidator(media_roots=[str(root)])

    with pytest.raises(PathSecurityError):
        validator.validate_output_path(str(forbidden))


def test_sanitize_filename_strips_dangerous_characters(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    validator = PathValidator(media_roots=[str(root)])

    sanitized = validator.sanitize_filename("../../etc/passwd;rm -rf|.mp4")

    assert ".." not in sanitized
    assert "/" not in sanitized
    assert sanitized.endswith(".mp4")


def test_sanitize_filename_truncates_and_preserves_extension(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    validator = PathValidator(media_roots=[str(root)])

    long_name = "a" * 260 + ".mp4"
    sanitized = validator.sanitize_filename(long_name, max_length=32)

    assert len(sanitized) <= 32
    assert sanitized.endswith(".mp4")
    assert sanitized.count("a") < len(long_name)


def test_get_validator_respects_singleton(tmp_path):
    root = tmp_path / "media"
    root.mkdir()

    first = get_validator(media_roots=[str(root)])
    second = get_validator()

    assert first is second
