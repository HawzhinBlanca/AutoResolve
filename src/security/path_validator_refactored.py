"""
Enterprise-Grade Path Validation and Security Module - REFACTORED
Improved for maintainability, testability, and security.

Architecture Changes:
- Single Responsibility Principle: Each class/method has ONE purpose
- Strategy Pattern: Multiple validators as independent strategies
- Builder Pattern: Configuration building with validation
- Early exit pattern: Fail fast without nested conditionals
"""

import errno
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import List, Optional, Set

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

# Security constraints
MAX_PATH_LENGTH = 4096
MAX_PATH_DEPTH = 20

# Allowed file extensions
ALLOWED_EXTENSIONS: Set[str] = {
    # Video formats
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".mxf",
    ".prores",
    # Audio formats
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    # Additional formats
    ".webm",
    ".ogg",
    ".m4v",
}

# Forbidden path patterns
FORBIDDEN_PATTERNS: List[str] = [
    "/..",
    "/../",
    "/.git/",
    "/.env",
    "/etc/",
    "/usr/bin/",
    "/bin/",
    "/sbin/",
    "/System/",
    "/Windows/",
    "/Program Files/",
    "/.ssh/",
    "/private/etc/",
    "/private/var/root/",
]


# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================


class PathSecurityError(Exception):
    """Path validation failed due to security violation."""

    pass


class PathConfigError(Exception):
    """Path validator configuration is invalid."""

    pass


# ============================================================================
# CONFIGURATION BUILDER (Builder Pattern)
# ============================================================================


@dataclass
class PathValidatorConfig:
    """Immutable configuration for PathValidator."""

    media_roots: List[Path]
    strict_mode: bool
    allow_symlinks: bool

    def validate_not_empty(self) -> None:
        """Ensure at least one root is configured."""
        if not self.media_roots:
            raise PathConfigError(
                "No media roots configured. Set ALLOWED_MEDIA_ROOTS env var "
                "or provide explicit media_roots."
            )


class ConfigBuilder:
    """Build and validate PathValidator configuration."""

    def __init__(self, strict_mode: bool = True, allow_symlinks: bool = False):
        self.strict_mode = strict_mode
        self.allow_symlinks = allow_symlinks
        self.roots: List[Path] = []

    def from_explicit_paths(self, paths: List[str]) -> "ConfigBuilder":
        """Add explicit media root paths."""
        if paths:
            self._validate_and_add_paths(paths, source="explicit")
        return self

    def from_environment(self) -> "ConfigBuilder":
        """Load roots from ALLOWED_MEDIA_ROOTS environment variable."""
        env_roots = os.getenv("ALLOWED_MEDIA_ROOTS", "").strip()
        if env_roots:
            paths = [p.strip() for p in env_roots.split(",") if p.strip()]
            self._validate_and_add_paths(paths, source="environment")
        return self

    def from_defaults(self) -> "ConfigBuilder":
        """Use intelligent defaults based on AUTORESOLVE_BASE_DIR or CWD."""
        defaults = self._compute_defaults()
        if defaults:
            self._validate_and_add_paths([str(p) for p in defaults], source="defaults")
        return self

    def build(self) -> PathValidatorConfig:
        """Build and return configuration."""
        config = PathValidatorConfig(
            media_roots=self.roots,
            strict_mode=self.strict_mode,
            allow_symlinks=self.allow_symlinks,
        )
        config.validate_not_empty()
        return config

    def _validate_and_add_paths(self, paths: List[str], source: str) -> None:
        """Validate and add paths from a source."""
        errors = []

        for path_str in paths:
            try:
                validated = self._validate_root_path(Path(path_str))
                self.roots.append(validated)
                logger.debug(f"Added media root from {source}: {validated}")
            except (PathConfigError, OSError) as e:
                error_msg = f"Invalid root from {source} '{path_str}': {e}"
                if self.strict_mode:
                    errors.append(error_msg)
                else:
                    logger.warning(error_msg)

        if errors and self.strict_mode:
            raise PathConfigError("\n".join(errors))

    @staticmethod
    def _validate_root_path(root: Path) -> Path:
        """Validate a single root path."""
        expanded = root.expanduser().resolve()

        if not expanded.is_absolute():
            raise PathConfigError(f"Must be absolute: {root}")

        if not expanded.exists():
            raise PathConfigError(f"Does not exist: {expanded}")

        if not os.access(expanded, os.R_OK):
            raise PathConfigError(f"Not readable: {expanded}")

        if _contains_forbidden_pattern(str(expanded)):
            raise PathConfigError(f"Contains forbidden pattern: {expanded}")

        return expanded

    @staticmethod
    def _compute_defaults() -> List[Path]:
        """Compute default media roots."""
        base = Path(os.getenv("AUTORESOLVE_BASE_DIR", ".")).resolve()
        return [
            base / "videos",
            base / "uploads",
            base / "media",
        ]


# ============================================================================
# VALIDATION STRATEGIES (Strategy Pattern)
# ============================================================================


class PathValidator(ABC):
    """Base validator following Strategy pattern."""

    @abstractmethod
    def validate(self, path: Path) -> None:
        """Validate path. Raise PathSecurityError if invalid."""
        pass


class BasicPathValidator(PathValidator):
    """Validates basic path properties (length, null bytes, etc.)."""

    def validate(self, path_str: str) -> None:
        """Check basic path properties."""
        if not path_str or not isinstance(path_str, str):
            raise PathSecurityError("Path must be non-empty string")

        if len(path_str) > MAX_PATH_LENGTH:
            raise PathSecurityError(f"Path exceeds {MAX_PATH_LENGTH} characters")

        if "\0" in path_str:
            raise PathSecurityError("Path contains null bytes")


class PathTraversalValidator(PathValidator):
    """Detects path traversal attempts."""

    def __init__(self, allowed_roots: List[Path]):
        self.allowed_roots = allowed_roots

    def validate(self, resolved_path: Path) -> None:
        """Check path is within allowed roots."""
        if self._is_within_allowed_roots(resolved_path):
            return

        logger.error(f"Path traversal attempt: {resolved_path}")
        raise PathSecurityError(f"Path outside allowed roots: {resolved_path}")

    def _is_within_allowed_roots(self, path: Path) -> bool:
        """Check if path is within any allowed root."""
        for root in self.allowed_roots:
            if self._is_relative_to(path, root):
                return True
        return False

    @staticmethod
    def _is_relative_to(path: Path, other: Path) -> bool:
        """Check if path is relative to other (Python 3.8/3.9 compatible)."""
        try:
            # Python 3.9+
            return path.is_relative_to(other)
        except AttributeError:
            # Python 3.8
            try:
                path.relative_to(other)
                return True
            except ValueError:
                return False


class ForbiddenPatternValidator(PathValidator):
    """Detects forbidden patterns in paths."""

    def validate(self, path_str: str) -> None:
        """Check path doesn't contain forbidden patterns."""
        if _contains_forbidden_pattern(path_str):
            patterns = ", ".join(FORBIDDEN_PATTERNS[:3])
            raise PathSecurityError(f"Path contains forbidden patterns: {patterns}...")


class FileTypeValidator(PathValidator):
    """Validates file extensions."""

    def validate(self, path: Path) -> None:
        """Check file has allowed extension."""
        if not path.suffix.lower() in ALLOWED_EXTENSIONS:
            raise PathSecurityError(f"File type not allowed: {path.suffix}")


class FileAccessValidator(PathValidator):
    """Validates file is accessible and not a symlink."""

    def __init__(self, allow_symlinks: bool = False):
        self.allow_symlinks = allow_symlinks

    def validate(self, path: Path) -> None:
        """Open file descriptor and validate file properties."""
        fd = None
        try:
            # Open with O_RDONLY, optionally reject symlinks
            flags = os.O_RDONLY
            if not self.allow_symlinks:
                flags |= os.O_NOFOLLOW

            fd = os.open(str(path), flags)

            # Validate file type via file descriptor
            stat_info = os.fstat(fd)
            if not S_ISREG(stat_info.st_mode):
                raise PathSecurityError(f"Not a regular file: {path}")

        except OSError as e:
            if e.errno == errno.EACCES:
                raise PathSecurityError(f"Permission denied: {path}")
            elif e.errno == errno.ELOOP:
                raise PathSecurityError(f"Too many symlinks: {path}")
            else:
                raise PathSecurityError(f"Cannot access file: {path}") from e
        finally:
            if fd is not None:
                os.close(fd)


class PathDepthValidator(PathValidator):
    """Prevents extremely deep path traversal."""

    def validate(self, path: Path) -> None:
        """Check path depth doesn't exceed maximum."""
        depth = len(path.parts)
        if depth > MAX_PATH_DEPTH:
            raise PathSecurityError(f"Path depth {depth} exceeds maximum {MAX_PATH_DEPTH}")


# ============================================================================
# MAIN VALIDATOR (Orchestrator)
# ============================================================================


class SecurePathValidator:
    """
    Main path validation orchestrator.

    Coordinates multiple validation strategies in a fail-fast approach.
    """

    def __init__(
        self,
        media_roots: Optional[List[str]] = None,
        strict_mode: bool = True,
        allow_symlinks: bool = False,
    ):
        """Initialize with configuration."""
        config = self._build_config(media_roots, strict_mode, allow_symlinks)
        self.allowed_roots = config.media_roots

        # Initialize validators (Composition over inheritance)
        self.validators = self._create_validators(config)

    def validate_path(self, user_path: str) -> Path:
        """
        Validate path and return resolved Path object.

        Raises PathSecurityError on any violation.

        Args:
            user_path: User-provided path string

        Returns:
            Validated, resolved Path object
        """
        # 1. Basic validation (fail fast)
        self.validators["basic"].validate(user_path)

        # 2. Resolve path
        resolved_path = Path(user_path).expanduser().resolve(strict=False)

        # 3. Depth check (catch early)
        self.validators["depth"].validate(resolved_path)

        # 4. Pattern checks
        self.validators["patterns"].validate(str(resolved_path))

        # 5. Traversal check
        self.validators["traversal"].validate(resolved_path)

        # 6. File access & type checks
        self.validators["access"].validate(resolved_path)
        self.validators["filetype"].validate(resolved_path)

        logger.info(f"Path validated: {resolved_path}")
        return resolved_path

    def _build_config(
        self,
        media_roots: Optional[List[str]],
        strict_mode: bool,
        allow_symlinks: bool,
    ) -> PathValidatorConfig:
        """Build configuration using builder pattern."""
        builder = ConfigBuilder(strict_mode, allow_symlinks)

        if media_roots:
            builder.from_explicit_paths(media_roots)
        elif os.getenv("ALLOWED_MEDIA_ROOTS"):
            builder.from_environment()
        else:
            builder.from_defaults()
            logger.warning("No ALLOWED_MEDIA_ROOTS set - using intelligent defaults")

        return builder.build()

    def _create_validators(self, config: PathValidatorConfig) -> dict:
        """Create validator instances (Factory pattern)."""
        return {
            "basic": BasicPathValidator(),
            "depth": PathDepthValidator(),
            "patterns": ForbiddenPatternValidator(),
            "traversal": PathTraversalValidator(config.media_roots),
            "access": FileAccessValidator(config.allow_symlinks),
            "filetype": FileTypeValidator(),
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def _contains_forbidden_pattern(path_str: str) -> bool:
    """Check if path contains any forbidden pattern."""
    normalized = path_str.rstrip("/")
    return any(pattern.rstrip("/") in normalized for pattern in FORBIDDEN_PATTERNS)


# ============================================================================
# PUBLIC API (Backward Compatible)
# ============================================================================


def validate_input_path(user_path: str) -> Path:
    """
    Public API for path validation.

    This is the main entry point for path validation throughout the system.
    """
    validator = SecurePathValidator()
    return validator.validate_path(user_path)
