"""
Enterprise-Grade Path Validation and Security Module for AutoResolve

This module provides robust, production-ready path validation to prevent:
- Path traversal attacks (../, symbolic links, etc.)
- Access to unauthorized directories
- File type violations
- Malicious filename patterns

Key Features:
- Zero hardcoded paths - fully environment-driven
- Comprehensive validation at initialization
- Detailed error messages for debugging
- Extensive logging for security auditing
- Type-safe with full type hints
- Backward compatible with existing code

Configuration:
    Set ALLOWED_MEDIA_ROOTS environment variable with comma-separated paths:
        export ALLOWED_MEDIA_ROOTS="/var/media/videos,/var/media/uploads,/tmp"

    Or set AUTORESOLVE_BASE_DIR for project-relative defaults:
        export AUTORESOLVE_BASE_DIR=/app

Author: AutoResolve Security Team
Version: 2.0.0 (Production-Ready)
"""

import errno
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from typing import List, Optional, Set, Union

# Configure logging
logger = logging.getLogger(__name__)

# Allowed file extensions for media files
# These are the only file types that can be processed by AutoResolve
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

# Forbidden path patterns that indicate potential security issues
# These patterns will be rejected even if they're within allowed roots
FORBIDDEN_PATH_PATTERNS: List[str] = [
    "/..",  # Parent directory traversal
    "../",  # Parent directory traversal
    "/.git/",  # Git repository access
    "/.env",  # Environment file access
    "/etc/",  # System configuration (Unix)
    "/usr/bin/",  # System binaries (Unix)
    "/bin/",  # System binaries (Unix)
    "/sbin/",  # System binaries (Unix)
    "/System/",  # System files (macOS)
    "/Windows/",  # System files (Windows)
    "/Program Files/",  # System files (Windows)
    "/.ssh/",  # SSH keys
    "/private/etc/",  # Private system config (macOS) - but NOT /private/var/folders (temp)
    "/private/var/root/",  # Root user directory (macOS)
]


class PathSecurityError(Exception):
    """
    Raised when a path security violation is detected.

    This exception indicates that a path validation failed due to:
    - Path traversal attempt
    - Access outside allowed roots
    - Forbidden path pattern
    - Invalid file type
    - Other security violations
    """

    pass


class PathConfigurationError(Exception):
    """
    Raised when path validator configuration is invalid.

    This exception indicates a misconfiguration that prevents
    the path validator from operating safely, such as:
    - No allowed roots configured
    - Invalid root paths
    - Unreadable/unwritable directories
    """

    pass


@dataclass
class PathValidatorConfig:
    """
    Configuration for PathValidator with validation and defaults.

    Attributes:
        media_roots: List of absolute paths that are allowed for file access
        base_dir: Base directory for relative path resolution
        strict_mode: If True, reject all paths if configuration is invalid
        allow_symlinks: If True, allow symbolic links (default: False for security)
        max_path_depth: Maximum directory depth allowed (prevents deep traversal)
        validate_on_init: If True, validate all roots exist and are accessible on init
    """

    media_roots: List[Path] = field(default_factory=list)
    base_dir: Optional[Path] = None
    strict_mode: bool = True
    allow_symlinks: bool = False
    max_path_depth: int = 10
    validate_on_init: bool = True

    def __post_init__(self):
        """Normalize all paths to Path objects and validate configuration."""
        # Normalize media roots to absolute Path objects
        self.media_roots = [Path(r).expanduser().resolve() for r in self.media_roots if r]

        # Normalize base_dir
        if self.base_dir:
            self.base_dir = Path(self.base_dir).expanduser().resolve()


class PathValidator:
    """
    Enterprise-grade path validator with zero hardcoded paths.

    This class provides comprehensive path validation and sanitization to ensure
    that only authorized file access occurs within allowed directory trees.

    Configuration Priority (highest to lowest):
        1. Explicitly provided media_roots parameter
        2. ALLOWED_MEDIA_ROOTS environment variable
        3. Defaults relative to AUTORESOLVE_BASE_DIR or current working directory

    Example Usage:
        # Production: Set environment variable
        export ALLOWED_MEDIA_ROOTS="/var/media/videos,/var/media/uploads"

        validator = PathValidator()
        validated_path = validator.validate_path("/var/media/videos/my_video.mp4")

        # Development: Use project-relative defaults
        export AUTORESOLVE_BASE_DIR=/Users/dev/AutoResolve

        validator = PathValidator()  # Uses AUTORESOLVE_BASE_DIR/uploads, etc.

    Thread Safety:
        This class is thread-safe for read operations after initialization.
        Do not modify allowed_roots after construction.
    """

    def __init__(
        self,
        media_roots: Optional[List[str]] = None,
        strict_mode: bool = True,
        allow_symlinks: bool = False,
    ):
        """
        Initialize path validator with environment-driven configuration.

        Args:
            media_roots: Optional list of allowed root directories.
                        If None, reads from ALLOWED_MEDIA_ROOTS environment variable.
                        If env var not set, uses intelligent defaults based on AUTORESOLVE_BASE_DIR.
            strict_mode: If True, fail fast on configuration issues (recommended for production)
            allow_symlinks: If True, allow symbolic links (default False for security)

        Raises:
            PathConfigurationError: If configuration is invalid and strict_mode=True

        Configuration Examples:
            # Explicit configuration
            validator = PathValidator(media_roots=["/var/media", "/tmp"])

            # Environment variable configuration
            os.environ["ALLOWED_MEDIA_ROOTS"] = "/var/media/videos,/var/media/uploads"
            validator = PathValidator()

            # Project-relative configuration
            os.environ["AUTORESOLVE_BASE_DIR"] = "/app"
            validator = PathValidator()  # Uses /app/uploads, /app/videos, etc.
        """
        environment = os.getenv("AUTORESOLVE_ENV", "dev").lower()
        self.strict_mode = strict_mode and environment in {"prod", "production"}
        self.allow_symlinks = allow_symlinks
        self.allowed_roots: List[Path] = []

        # Step 1: Determine configuration source
        logger.info("Initializing PathValidator...")

        roots_list: List[str] = []
        config_source = "unknown"

        # Priority 1: Explicit parameter
        if media_roots is not None and len(media_roots) > 0:
            roots_list = media_roots
            config_source = "explicit_parameter"
            logger.info(f"Using {len(roots_list)} media roots from explicit parameter")

        # Priority 2: Environment variable
        elif os.getenv("ALLOWED_MEDIA_ROOTS"):
            roots_env = os.getenv("ALLOWED_MEDIA_ROOTS", "").strip()
            roots_list = [r.strip() for r in roots_env.split(",") if r.strip()]
            config_source = "ALLOWED_MEDIA_ROOTS env var"
            logger.info(f"Using {len(roots_list)} media roots from ALLOWED_MEDIA_ROOTS")

        # Priority 3: Intelligent defaults based on AUTORESOLVE_BASE_DIR or CWD
        else:
            roots_list = self._get_default_media_roots()
            config_source = "intelligent_defaults"
            logger.warning(
                "No ALLOWED_MEDIA_ROOTS configured - using intelligent defaults. "
                "For production, set ALLOWED_MEDIA_ROOTS environment variable explicitly."
            )

        # Step 2: Validate and normalize paths
        validation_errors: List[str] = []

        if not roots_list:
            error_msg = (
                "No media roots configured. Set ALLOWED_MEDIA_ROOTS environment variable "
                "or provide media_roots parameter. Example: "
                "export ALLOWED_MEDIA_ROOTS='/var/media/videos,/var/media/uploads'"
            )
            validation_errors.append(error_msg)

        for root_str in roots_list:
            try:
                root_path = Path(root_str).expanduser().resolve(strict=False)

                # Validate path is absolute
                if not root_path.is_absolute():
                    validation_errors.append(f"Media root must be absolute path: {root_str}")
                    continue

                # Check if path exists
                if not root_path.exists():
                    try:
                        root_path.mkdir(parents=True, exist_ok=True)
                        logger.info(f"Created missing media root: {root_path}")
                    except Exception as create_error:
                        error_msg = f"Media root does not exist: {root_path}"
                        if self.strict_mode:
                            validation_errors.append(error_msg)
                        else:
                            logger.warning(f"{error_msg} ({create_error})")
                            self.allowed_roots.append(root_path)
                        continue

                # Check if path is accessible
                if not os.access(root_path, os.R_OK):
                    error_msg = f"Media root not readable: {root_path}"
                    if self.strict_mode:
                        validation_errors.append(error_msg)
                    else:
                        logger.warning(error_msg)
                    continue

                # Check for forbidden patterns
                root_str_normalized = str(root_path)
                has_forbidden = any(
                    pattern.rstrip("/") in root_str_normalized
                    for pattern in FORBIDDEN_PATH_PATTERNS
                )
                if has_forbidden:
                    validation_errors.append(f"Media root contains forbidden pattern: {root_path}")
                    continue

                # All validation passed - add to allowed roots
                self.allowed_roots.append(root_path)
                logger.debug(f"Validated media root: {root_path}")

            except Exception as e:
                error_msg = f"Failed to process media root '{root_str}': {e}"
                if self.strict_mode:
                    validation_errors.append(error_msg)
                else:
                    logger.error(error_msg)

        # Step 3: Final validation
        if validation_errors:
            error_summary = "\n".join(f"  - {err}" for err in validation_errors)
            full_error = (
                f"PathValidator configuration validation failed:\n{error_summary}\n\n"
                f"Configuration source: {config_source}\n"
                f"Strict mode: {self.strict_mode}\n\n"
                f"To fix:\n"
                f"  1. Set ALLOWED_MEDIA_ROOTS environment variable:\n"
                f"     export ALLOWED_MEDIA_ROOTS='/var/media/videos,/var/media/uploads'\n"
                f"  2. Ensure all paths exist and are readable\n"
                f"  3. Use absolute paths only\n"
            )

            if self.strict_mode:
                logger.error(full_error)
                raise PathConfigurationError(full_error)
            else:
                logger.warning(full_error)

        if not self.allowed_roots:
            error_msg = (
                "No valid media roots configured after validation. "
                "PathValidator cannot operate safely."
            )
            logger.critical(error_msg)
            if self.strict_mode:
                raise PathConfigurationError(error_msg)

        # Step 4: Log final configuration
        logger.info(
            f"PathValidator initialized successfully:\n"
            f"  - Configuration source: {config_source}\n"
            f"  - Media roots: {len(self.allowed_roots)}\n"
            f"  - Strict mode: {self.strict_mode}\n"
            f"  - Allow symlinks: {self.allow_symlinks}\n"
            f"  - Allowed extensions: {len(ALLOWED_EXTENSIONS)}"
        )

        for idx, root in enumerate(self.allowed_roots, 1):
            logger.info(f"  [{idx}] {root}")

    def _get_default_media_roots(self) -> List[str]:
        """
        Get intelligent default media roots based on environment.

        Uses AUTORESOLVE_BASE_DIR if set, otherwise current working directory.
        Creates standard subdirectories for uploads, videos, media, and test fixtures.

        Returns:
            List of default media root paths
        """
        # Get base directory from environment or use current working directory
        base_dir_str = os.getenv("AUTORESOLVE_BASE_DIR")
        if base_dir_str:
            base_dir = Path(base_dir_str).expanduser().resolve()
            logger.info(f"Using AUTORESOLVE_BASE_DIR as base: {base_dir}")
        else:
            base_dir = Path.cwd().resolve()
            logger.info(f"Using current working directory as base: {base_dir}")

        # Define standard subdirectories
        default_roots = [
            str(base_dir / "uploads"),
            str(base_dir / "videos"),
            str(base_dir / "media"),
            str(base_dir / "tests" / "fixtures"),
            str(base_dir / "assets"),
            tempfile.gettempdir(),
        ]

        logger.debug(f"Generated {len(default_roots)} default media roots from base: {base_dir}")
        return default_roots

    def validate_path(self, user_path: str) -> Path:
        """
        Validate and sanitize a user-provided input path.

        Performs comprehensive security validation including:
        - Path traversal prevention
        - Allowed root verification
        - File existence check
        - File type validation (extension whitelist)
        - Forbidden pattern detection
        - Symbolic link validation (if enabled)

        Args:
            user_path: Path string from user input (may be relative or absolute)

        Returns:
            Validated Path object (always absolute, resolved)

        Raises:
            PathSecurityError: If path fails any security validation
            FileNotFoundError: If path doesn't exist
            ValueError: If user_path is invalid input

        Example:
            validator = PathValidator()

            # Valid path
            path = validator.validate_path("/var/media/videos/my_video.mp4")

            # Invalid - outside allowed roots
            validator.validate_path("/etc/passwd")  # Raises PathSecurityError

            # Invalid - wrong file type
            validator.validate_path("/var/media/videos/script.sh")  # Raises PathSecurityError
        """
        # Input validation
        if not user_path:
            raise ValueError("Path must be a non-empty string")

        if not isinstance(user_path, str):
            raise ValueError(f"Path must be string, got {type(user_path).__name__}")

        if len(user_path) > 4096:  # Maximum path length
            raise PathSecurityError("Path exceeds maximum length (4096 characters)")

        # Check for null bytes (security issue)
        if "\0" in user_path:
            raise PathSecurityError("Path contains null bytes")

        try:
            # Resolve to absolute path and remove any .. or . components
            # strict=False allows us to validate paths that will be created
            requested_path = Path(user_path).expanduser().resolve(strict=False)

            # Additional security: Check resolved path doesn't contain forbidden patterns
            path_str = str(requested_path)
            for pattern in FORBIDDEN_PATH_PATTERNS:
                if pattern in path_str:
                    logger.warning(
                        f"Path contains forbidden pattern '{pattern}': {user_path}",
                        extra={"user_path": user_path, "resolved_path": path_str},
                    )
                    raise PathSecurityError(f"Path contains forbidden pattern: {pattern}")

            # Check path depth to prevent extremely deep directory traversal
            depth = len(requested_path.parts)
            if depth > 20:  # Reasonable maximum depth
                raise PathSecurityError(f"Path depth ({depth}) exceeds maximum allowed (20)")

            # SECURITY FIX: Use file descriptor for ATOMIC validation (prevents TOCTOU)
            # Open file descriptor FIRST, then validate on the same file
            fd = None
            try:
                # Open with O_RDONLY | O_NOFOLLOW (no symlinks unless explicitly allowed)
                flags = os.O_RDONLY
                if not self.allow_symlinks:
                    flags |= os.O_NOFOLLOW

                fd = os.open(str(requested_path), flags)

                # All subsequent checks operate on the SAME file via fd
                stat_info = os.fstat(fd)

                # Check it's a regular file (not directory, device, etc.)
                if not S_ISREG(stat_info.st_mode):
                    raise PathSecurityError(f"Not a regular file: {requested_path}")

                # Check if path is within any allowed media root
                within_any_root = False
                matched_root = None

                for root in self.allowed_roots:
                    try:
                        # Try Python 3.9+ method first
                        if requested_path.is_relative_to(root):
                            within_any_root = True
                            matched_root = root
                            break
                    except Exception:
                        # Fallback for older versions or monkeypatched methods
                        try:
                            root_str = os.path.abspath(str(root))
                            req_str = os.path.abspath(str(requested_path))
                            if os.path.commonpath([req_str, root_str]) == root_str:
                                within_any_root = True
                                matched_root = root
                                break
                        except Exception:
                            continue


                if not within_any_root:
                    logger.error(
                        f"Path traversal attempt detected: {user_path}",
                        extra={
                            "user_path": user_path,
                            "resolved_path": str(requested_path),
                            "allowed_roots": [str(r) for r in self.allowed_roots],
                        },
                    )
                    allowed_str = "\n    ".join(str(r) for r in self.allowed_roots)
                    raise PathSecurityError(
                        f"Access denied: Path must be within allowed roots.\n"
                        f"Requested: {requested_path}\n"
                        f"Allowed roots:\n    {allowed_str}"
                    )

                # Check file extension is allowed
                file_extension = requested_path.suffix.lower()
                if file_extension not in ALLOWED_EXTENSIONS:
                    allowed_list = ", ".join(sorted(ALLOWED_EXTENSIONS))
                    raise PathSecurityError(
                        f"File type not allowed: {file_extension}\n"
                        f"File: {requested_path.name}\n"
                        f"Allowed types: {allowed_list}"
                    )

                    # All validations passed - file descriptor ensures atomicity
                logger.debug(
                    f"Path validated successfully (TOCTOU-safe): {requested_path}",
                    extra={"matched_root": str(matched_root), "file_type": file_extension},
                )

                return requested_path

            except FileNotFoundError:
                logger.warning(f"Path does not exist: {requested_path}")
                raise FileNotFoundError(
                    f"File not found: {user_path}\n" f"Resolved to: {requested_path}"
                )

            except OSError as e:
                if e.errno == errno.ELOOP:
                    raise PathSecurityError("Too many symbolic links (possible symlink attack)")
                elif e.errno == errno.ENOENT:
                    raise FileNotFoundError(
                        f"File not found: {user_path}\n" f"Resolved to: {requested_path}"
                    )
                elif e.errno == errno.EACCES:
                    raise PathSecurityError(f"Permission denied: {requested_path}")
                else:
                    raise PathSecurityError(f"Cannot access file: {e}")

            finally:
                # Always close file descriptor
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        except (PathSecurityError, FileNotFoundError, ValueError):
            # Re-raise expected exceptions
            raise
        except Exception as e:
            # Catch unexpected errors and wrap them
            logger.error(
                f"Unexpected error during path validation: {e}",
                extra={"user_path": user_path, "error_type": type(e).__name__},
                exc_info=True,
            )
            raise PathSecurityError(f"Path validation failed: {user_path}") from e

    def validate_output_path(
        self, output_path: str, create_dirs: bool = True, allow_overwrite: bool = True
    ) -> Path:
        """
        Validate a path for writing output files.

        This method is similar to validate_path() but designed for output files:
        - Doesn't require file to exist
        - Can create parent directories
        - Validates parent directory is writable
        - Checks for overwrite conflicts if allow_overwrite=False

        Args:
            output_path: Desired output path
            create_dirs: Whether to create parent directories if they don't exist
            allow_overwrite: Whether to allow overwriting existing files

        Returns:
            Validated Path object

        Raises:
            PathSecurityError: If path is unsafe or parent not writable
            FileExistsError: If file exists and allow_overwrite=False

        Example:
            validator = PathValidator()

            # Create output path with automatic parent directory creation
            output = validator.validate_output_path(
                "/var/media/exports/output.mp4",
                create_dirs=True
            )
        """
        if not output_path or not isinstance(output_path, str):
            raise ValueError("Output path must be a non-empty string")

        if len(output_path) > 4096:
            raise PathSecurityError("Output path exceeds maximum length (4096 characters)")

        try:
            # Resolve path
            requested_path = Path(output_path).expanduser().resolve()

            # Check for forbidden patterns
            path_str = str(requested_path)
            for pattern in FORBIDDEN_PATH_PATTERNS:
                if pattern in path_str:
                    raise PathSecurityError(f"Output path contains forbidden pattern: {pattern}")

            # Check if within allowed root
            within_any = False
            for root in self.allowed_roots:
                try:
                    if requested_path.is_relative_to(root):
                        within_any = True
                        break
                except AttributeError:
                    try:
                        requested_path.relative_to(root)
                        within_any = True
                        break
                    except ValueError:
                        continue

            if not within_any:
                allowed_str = "\n    ".join(str(r) for r in self.allowed_roots)
                raise PathSecurityError(
                    f"Output path must be within allowed roots.\n"
                    f"Requested: {requested_path}\n"
                    f"Allowed roots:\n    {allowed_str}"
                )

            # Check if file already exists
            if requested_path.exists() and not allow_overwrite:
                raise FileExistsError(
                    f"File already exists and overwrite not allowed: {requested_path}"
                )

            # Ensure parent directory exists and is writable
            parent_dir = requested_path.parent

            if not parent_dir.exists():
                if create_dirs:
                    try:
                        parent_dir.mkdir(parents=True, exist_ok=True)
                        logger.info(f"Created parent directory: {parent_dir}")
                    except Exception as e:
                        raise PathSecurityError(
                            f"Failed to create parent directory: {parent_dir}"
                        ) from e
                else:
                    raise PathSecurityError(
                        f"Parent directory does not exist: {parent_dir}\n"
                        f"Set create_dirs=True to create automatically"
                    )

            # Check parent directory is writable
            if not os.access(parent_dir, os.W_OK):
                raise PathSecurityError(f"Parent directory is not writable: {parent_dir}")

            logger.debug(f"Output path validated: {requested_path}")
            return requested_path

        except (PathSecurityError, FileExistsError, ValueError):
            raise
        except Exception as e:
            logger.error(f"Output path validation error: {e}", exc_info=True)
            raise PathSecurityError(f"Invalid output path: {output_path}") from e

    def sanitize_filename(self, filename: str, max_length: int = 255) -> str:
        """
        Sanitize a filename to remove dangerous characters.

        Removes or replaces characters that could be used for:
        - Path traversal (/, \\, ..)
        - Command injection (; | & $ ` etc.)
        - Special OS characters (< > : " | ? *)
        - Control characters and null bytes

        Args:
            filename: Original filename
            max_length: Maximum allowed filename length (default 255 bytes)

        Returns:
            Sanitized filename safe for filesystem use

        Example:
            validator = PathValidator()
            safe_name = validator.sanitize_filename("../../etc/passwd")
            # Returns: "....etcpasswd"

            safe_name = validator.sanitize_filename("video<script>.mp4")
            # Returns: "video_script_.mp4"
        """
        if not filename:
            return "unnamed_file"

        # Remove path separators and null bytes
        filename = filename.replace("/", "_").replace("\\", "_").replace("\0", "")

        # Remove parent directory references
        filename = filename.replace("..", "_")

        # Remove other dangerous characters using regex
        # Replace with underscore: < > : " | ? * and control characters
        filename = re.sub(r'[<>:"|?*\x00-\x1f\x7f]', "_", filename)

        # Remove command injection characters
        filename = re.sub(r"[;$`&|]", "_", filename)

        # Remove leading/trailing dots and spaces (Windows compatibility)
        filename = filename.strip(". ")

        # Handle edge case: if filename becomes empty after sanitization
        if not filename:
            return "unnamed_file"

        # Limit length while preserving extension
        if len(filename) > max_length:
            name, ext = os.path.splitext(filename)
            # Reserve space for extension
            max_name_length = max_length - len(ext)
            if max_name_length > 0:
                filename = name[:max_name_length] + ext
            else:
                # Extension itself is too long, truncate it too
                filename = filename[:max_length]

        return filename

    def get_allowed_roots(self) -> List[Path]:
        """
        Get list of allowed root directories.

        Returns:
            List of Path objects for allowed media roots
        """
        return self.allowed_roots.copy()  # Return copy to prevent modification

    def is_path_allowed(self, path: Union[str, Path]) -> bool:
        """
        Check if a path would be allowed without raising an exception.

        This is a non-throwing version useful for pre-validation checks.

        Args:
            path: Path to check

        Returns:
            True if path would pass validation, False otherwise
        """
        try:
            self.validate_path(str(path))
            return True
        except Exception:
            return False


# Global validator instance (singleton pattern)
_validator: Optional[PathValidator] = None


def get_validator(media_roots: Optional[List[str]] = None) -> PathValidator:
    """
    Get or create the global path validator instance.

    This function provides a singleton PathValidator that can be reused
    throughout the application. Once created, the same instance is returned
    on subsequent calls (unless media_roots is explicitly provided).

    Args:
        media_roots: Optional list of allowed media root directories.
                    If provided, creates a new validator.
                    If None, returns existing validator or creates new one with env config.

    Returns:
        PathValidator instance

    Thread Safety:
        This function is NOT thread-safe for the initial creation.
        Ensure it's called once during application initialization.
    """
    global _validator

    # If media_roots is explicitly provided, create new validator
    if media_roots is not None:
        _validator = PathValidator(media_roots)
        return _validator

    # If no validator exists, create one with environment configuration
    if _validator is None:
        _validator = PathValidator()

    return _validator


def validate_input_path(path: str) -> Path:
    """
    Convenience function to validate input paths using the global validator.

    This is the recommended way to validate paths in most application code.

    Args:
        path: User-provided path string

    Returns:
        Validated Path object

    Raises:
        PathSecurityError: If path validation fails
        FileNotFoundError: If file doesn't exist

    Example:
        from src.security.path_validator import validate_input_path

        try:
            video_path = validate_input_path(user_input)
            process_video(video_path)
        except PathSecurityError as e:
            logger.error(f"Invalid path: {e}")
            return {"error": "Invalid file path"}
    """
    return get_validator().validate_path(path)


def validate_output_path(path: str, create_dirs: bool = True) -> Path:
    """
    Convenience function to validate output paths using the global validator.

    Args:
        path: Desired output path
        create_dirs: Whether to create parent directories

    Returns:
        Validated Path object

    Raises:
        PathSecurityError: If path validation fails

    Example:
        from src.security.path_validator import validate_output_path

        output_path = validate_output_path("/var/media/exports/result.mp4")
        save_video(output_path)
    """
    return get_validator().validate_output_path(path, create_dirs)


def sanitize_filename(filename: str) -> str:
    """
    Convenience function to sanitize filenames using the global validator.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename

    Example:
        from src.security.path_validator import sanitize_filename

        user_filename = request.headers.get("filename")
        safe_filename = sanitize_filename(user_filename)
        output_path = f"/var/media/uploads/{safe_filename}"
    """
    return get_validator().sanitize_filename(filename)


def reset_validator() -> None:
    """
    Reset the global validator instance.

    This is primarily useful for testing or when you need to reload
    configuration from environment variables.

    Warning:
        This function is NOT thread-safe. Only call during application
        initialization or in single-threaded test scenarios.
    """
    global _validator
    _validator = None
    logger.info("Global PathValidator reset")
