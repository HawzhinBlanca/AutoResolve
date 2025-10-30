"""
Path validation and security utilities for AutoResolve.
Prevents path traversal attacks and validates file access.
"""

import os
from pathlib import Path
from typing import Optional, List, Set
import logging

logger = logging.getLogger(__name__)

# Allowed file extensions for media files
ALLOWED_EXTENSIONS: Set[str] = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".mxf",
    ".prores",
    ".mp3",
    ".wav",
    ".m4a",
}


class PathSecurityError(Exception):
    """Raised when a path security violation is detected."""

    pass


class PathValidator:
    """Validates and sanitizes file paths for security."""

    def __init__(self, media_roots: Optional[List[str]] = None):
        """
        Initialize path validator with allowed media roots.

        Args:
            media_roots: List of root directories for media files.
                        If None, uses ALLOWED_MEDIA_ROOTS env variable.
        """
        roots_env = os.getenv("ALLOWED_MEDIA_ROOTS", "").strip()
        env_roots = [r for r in (roots_env.split(",") if roots_env else []) if r.strip()]
        roots_list = media_roots if media_roots is not None and len(media_roots) > 0 else env_roots

        if not roots_list:
            # Default fallback for development
            roots_list = ["/Users/hawzhin/Videos", "/Users/hawzhin/AutoResolve"]

        self.allowed_roots: List[Path] = [Path(r).expanduser().resolve() for r in roots_list]
        logger.info(f"PathValidator initialized with media roots: {self.allowed_roots}")

    def validate_path(self, user_path: str) -> Path:
        """
        Validate and sanitize a user-provided path.

        Args:
            user_path: Path string from user input

        Returns:
            Validated Path object

        Raises:
            PathSecurityError: If path traversal attempt detected
            FileNotFoundError: If path doesn't exist
        """
        if not user_path or not isinstance(user_path, str):
            raise PathSecurityError("Path must be a non-empty string")

        try:
            # Resolve to absolute path and remove any .. or . components
            requested_path = Path(user_path).expanduser().resolve(strict=False)

            # Check if path is within any allowed media root
            within_any = False
            for root in self.allowed_roots:
                try:
                    if requested_path.is_relative_to(root):
                        within_any = True
                        break
                except Exception:
                    # Fallback for older Python versions
                    try:
                        requested_path.relative_to(root)
                        within_any = True
                        break
                    except ValueError:
                        continue

            if not within_any:
                logger.error(f"Path traversal attempt detected: {user_path}")
                allowed_str = ", ".join(str(r) for r in self.allowed_roots)
                raise PathSecurityError(f"Access denied: Path must be within one of: {allowed_str}")

            # Check if path exists
            if not requested_path.exists():
                logger.warning(f"Path does not exist: {requested_path}")
                raise FileNotFoundError(f"File not found: {user_path}")

            # Check if it's a file (not directory)
            if requested_path.is_dir():
                raise PathSecurityError("Directory access not allowed, must be a file")

            # Check file extension is allowed
            if requested_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                raise PathSecurityError(
                    f"File type not allowed: {requested_path.suffix}. "
                    f"Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                )

            logger.debug(f"Path validated successfully: {requested_path}")
            return requested_path

        except (PathSecurityError, FileNotFoundError):
            raise
        except Exception as e:
            logger.error(f"Path validation error: {e}")
            raise PathSecurityError(f"Invalid path: {user_path}")

    def validate_output_path(self, output_path: str, create_dirs: bool = True) -> Path:
        """
        Validate a path for writing output files.

        Args:
            output_path: Desired output path
            create_dirs: Whether to create parent directories if they don't exist

        Returns:
            Validated Path object

        Raises:
            PathSecurityError: If path is unsafe
        """
        if not output_path or not isinstance(output_path, str):
            raise PathSecurityError("Output path must be a non-empty string")

        try:
            # Resolve path
            requested_path = Path(output_path).expanduser().resolve()

            # Check if within allowed root
            within_any = False
            for root in self.allowed_roots:
                try:
                    if requested_path.is_relative_to(root):
                        within_any = True
                        break
                except Exception:
                    try:
                        requested_path.relative_to(root)
                        within_any = True
                        break
                    except ValueError:
                        continue

            if not within_any:
                allowed_str = ", ".join(str(r) for r in self.allowed_roots)
                raise PathSecurityError(f"Output path must be within one of: {allowed_str}")

            # Prevent overwriting system files
            forbidden_patterns = ["..", "/etc/", "/usr/", "/bin/", "/sbin/", "/System/"]
            path_str = str(requested_path)
            if any(pattern in path_str for pattern in forbidden_patterns):
                raise PathSecurityError("Forbidden path pattern detected")

            # Ensure parent directory exists and is writable
            parent_dir = requested_path.parent
            if not parent_dir.exists():
                if create_dirs:
                    parent_dir.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created parent directory: {parent_dir}")
                else:
                    raise PathSecurityError(f"Parent directory does not exist: {parent_dir}")

            if not os.access(parent_dir, os.W_OK):
                raise PathSecurityError(f"Parent directory is not writable: {parent_dir}")

            return requested_path

        except PathSecurityError:
            raise
        except Exception as e:
            logger.error(f"Output path validation error: {e}")
            raise PathSecurityError(f"Invalid output path: {output_path}")

    def sanitize_filename(self, filename: str, max_length: int = 255) -> str:
        """
        Sanitize a filename to remove dangerous characters.

        Args:
            filename: Original filename
            max_length: Maximum allowed filename length

        Returns:
            Sanitized filename
        """
        import re

        if not filename:
            return "unnamed"

        # Remove path separators and null bytes
        filename = filename.replace("/", "_").replace("\\", "_").replace("\0", "")

        # Remove other dangerous characters
        filename = re.sub(r'[<>:"|?*]', "_", filename)

        # Remove leading/trailing dots and spaces
        filename = filename.strip(". ")

        # Limit length
        if len(filename) > max_length:
            name, ext = os.path.splitext(filename)
            filename = name[: max_length - len(ext)] + ext

        return filename or "unnamed"


# Global validator instance
_validator: Optional[PathValidator] = None


def get_validator(media_roots: Optional[List[str]] = None) -> PathValidator:
    """
    Get or create the global path validator.

    Args:
        media_roots: Optional list of allowed media root directories.
                    If None, uses existing validator or creates new one with env config.

    Returns:
        PathValidator instance
    """
    global _validator
    if _validator is None or media_roots is not None:
        _validator = PathValidator(media_roots)
    return _validator


def validate_input_path(path: str) -> Path:
    """
    Convenience function to validate input paths.

    Args:
        path: User-provided path string

    Returns:
        Validated Path object

    Raises:
        PathSecurityError: If path validation fails
        FileNotFoundError: If file doesn't exist
    """
    return get_validator().validate_path(path)


def validate_output_path(path: str, create_dirs: bool = True) -> Path:
    """
    Convenience function to validate output paths.

    Args:
        path: Desired output path
        create_dirs: Whether to create parent directories

    Returns:
        Validated Path object

    Raises:
        PathSecurityError: If path validation fails
    """
    return get_validator().validate_output_path(path, create_dirs)


def sanitize_filename(filename: str) -> str:
    """
    Convenience function to sanitize filenames.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename
    """
    return get_validator().sanitize_filename(filename)
