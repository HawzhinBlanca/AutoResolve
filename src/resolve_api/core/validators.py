"""
Input validators for DaVinci Resolve API.

This module provides validation functions to ensure inputs are valid before
passing them to the Resolve API.
"""

import re
from pathlib import Path
from typing import Any, List, Optional, Union

from .exceptions import ValidationError
from .types import (
    FrameRate,
    MarkerColor,
    Resolution,
    ResolvePageType,
    RGBColor,
    Timecode,
    TrackType,
)

# ============================================================================
# Basic Type Validators
# ============================================================================


def validate_string(
    value: Any, field: str, min_length: int = 1, max_length: Optional[int] = None
) -> str:
    """
    Validate that value is a non-empty string.

    Args:
        value: Value to validate
        field: Field name for error messages
        min_length: Minimum string length (default: 1)
        max_length: Maximum string length (optional)

    Returns:
        str: Validated string

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, str):
        raise ValidationError(field, value, "must be a string")

    if len(value) < min_length:
        raise ValidationError(field, value, f"must be at least {min_length} characters")

    if max_length and len(value) > max_length:
        raise ValidationError(field, value, f"must be at most {max_length} characters")

    return value


def validate_int(
    value: Any, field: str, min_value: Optional[int] = None, max_value: Optional[int] = None
) -> int:
    """
    Validate that value is an integer within optional bounds.

    Args:
        value: Value to validate
        field: Field name for error messages
        min_value: Minimum value (optional)
        max_value: Maximum value (optional)

    Returns:
        int: Validated integer

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, int):
        raise ValidationError(field, value, "must be an integer")

    if min_value is not None and value < min_value:
        raise ValidationError(field, value, f"must be at least {min_value}")

    if max_value is not None and value > max_value:
        raise ValidationError(field, value, f"must be at most {max_value}")

    return value


def validate_float(
    value: Any, field: str, min_value: Optional[float] = None, max_value: Optional[float] = None
) -> float:
    """
    Validate that value is a float within optional bounds.

    Args:
        value: Value to validate
        field: Field name for error messages
        min_value: Minimum value (optional)
        max_value: Maximum value (optional)

    Returns:
        float: Validated float

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, (int, float)):
        raise ValidationError(field, value, "must be a number")

    value = float(value)

    if min_value is not None and value < min_value:
        raise ValidationError(field, value, f"must be at least {min_value}")

    if max_value is not None and value > max_value:
        raise ValidationError(field, value, f"must be at most {max_value}")

    return value


def validate_bool(value: Any, field: str) -> bool:
    """
    Validate that value is a boolean.

    Args:
        value: Value to validate
        field: Field name for error messages

    Returns:
        bool: Validated boolean

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, bool):
        raise ValidationError(field, value, "must be a boolean")

    return value


# ============================================================================
# Path Validators
# ============================================================================


def validate_path(path: Union[str, Path], field: str, must_exist: bool = True) -> Path:
    """
    Validate that path is a valid filesystem path.

    Args:
        path: Path to validate
        field: Field name for error messages
        must_exist: If True, path must exist (default: True)

    Returns:
        Path: Validated path

    Raises:
        ValidationError: If validation fails
    """
    if isinstance(path, str):
        path = Path(path)
    elif not isinstance(path, Path):
        raise ValidationError(field, path, "must be a string or Path object")

    if must_exist and not path.exists():
        raise ValidationError(field, path, "path does not exist")

    return path


def validate_file(
    file_path: Union[str, Path], field: str, extensions: Optional[List[str]] = None
) -> Path:
    """
    Validate that file_path is a valid file.

    Args:
        file_path: File path to validate
        field: Field name for error messages
        extensions: List of allowed extensions (e.g., [".mp4", ".mov"])

    Returns:
        Path: Validated file path

    Raises:
        ValidationError: If validation fails
    """
    path = validate_path(file_path, field, must_exist=True)

    if not path.is_file():
        raise ValidationError(field, path, "must be a file")

    if extensions:
        if path.suffix.lower() not in [ext.lower() for ext in extensions]:
            raise ValidationError(field, path, f"must have extension: {', '.join(extensions)}")

    return path


def validate_directory(dir_path: Union[str, Path], field: str, must_exist: bool = True) -> Path:
    """
    Validate that dir_path is a valid directory.

    Args:
        dir_path: Directory path to validate
        field: Field name for error messages
        must_exist: If True, directory must exist (default: True)

    Returns:
        Path: Validated directory path

    Raises:
        ValidationError: If validation fails
    """
    path = validate_path(dir_path, field, must_exist=must_exist)

    if must_exist and not path.is_dir():
        raise ValidationError(field, path, "must be a directory")

    return path


# ============================================================================
# Timecode Validators
# ============================================================================


def validate_timecode(timecode: Timecode, field: str) -> str:
    """
    Validate timecode format (HH:MM:SS:FF or frame number).

    Args:
        timecode: Timecode string or frame number
        field: Field name for error messages

    Returns:
        str: Validated timecode string

    Raises:
        ValidationError: If validation fails
    """
    if isinstance(timecode, int):
        # Frame number - validate it's non-negative
        if timecode < 0:
            raise ValidationError(field, timecode, "frame number must be non-negative")
        # Convert to string for API
        return str(timecode)

    if not isinstance(timecode, str):
        raise ValidationError(
            field, timecode, "must be a timecode string (HH:MM:SS:FF) or frame number"
        )

    # Validate timecode format
    pattern = r"^\d{1,2}:\d{2}:\d{2}:\d{2}$"
    if not re.match(pattern, timecode):
        raise ValidationError(
            field, timecode, "must be in format HH:MM:SS:FF (e.g., '01:00:00:00')"
        )

    return timecode


# ============================================================================
# Frame Rate Validators
# ============================================================================


def validate_frame_rate(frame_rate: FrameRate, field: str) -> str:
    """
    Validate frame rate (as string or number).

    Args:
        frame_rate: Frame rate value
        field: Field name for error messages

    Returns:
        str: Validated frame rate string

    Raises:
        ValidationError: If validation fails
    """
    if isinstance(frame_rate, (int, float)):
        if frame_rate <= 0:
            raise ValidationError(field, frame_rate, "must be positive")
        return str(frame_rate)

    if isinstance(frame_rate, str):
        # Try to parse as number
        try:
            fps = float(frame_rate)
            if fps <= 0:
                raise ValidationError(field, frame_rate, "must be positive")
            return frame_rate
        except ValueError:
            raise ValidationError(field, frame_rate, "must be a valid frame rate")

    raise ValidationError(field, frame_rate, "must be a number or numeric string")


# ============================================================================
# Resolution Validators
# ============================================================================


def validate_resolution(resolution: Resolution, field: str) -> tuple[int, int]:
    """
    Validate resolution tuple (width, height).

    Args:
        resolution: Resolution tuple
        field: Field name for error messages

    Returns:
        tuple[int, int]: Validated resolution

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(resolution, (tuple, list)):
        raise ValidationError(field, resolution, "must be a tuple of (width, height)")

    if len(resolution) != 2:
        raise ValidationError(field, resolution, "must have exactly 2 elements (width, height)")

    width, height = resolution

    if not isinstance(width, int) or not isinstance(height, int):
        raise ValidationError(field, resolution, "width and height must be integers")

    if width <= 0 or height <= 0:
        raise ValidationError(field, resolution, "width and height must be positive")

    return (width, height)


# ============================================================================
# Color Validators
# ============================================================================


def validate_rgb_color(color: RGBColor, field: str) -> tuple[float, float, float]:
    """
    Validate RGB color tuple (0.0-1.0 range).

    Args:
        color: RGB color tuple
        field: Field name for error messages

    Returns:
        tuple[float, float, float]: Validated RGB color

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(color, (tuple, list)):
        raise ValidationError(field, color, "must be a tuple of (r, g, b)")

    if len(color) != 3:
        raise ValidationError(field, color, "must have exactly 3 elements (r, g, b)")

    r, g, b = color

    for component in [r, g, b]:
        if not isinstance(component, (int, float)):
            raise ValidationError(field, color, "r, g, b must be numbers")
        if component < 0.0 or component > 1.0:
            raise ValidationError(field, color, "r, g, b must be in range 0.0-1.0")

    return (float(r), float(g), float(b))


def validate_marker_color(color: str, field: str) -> str:
    """
    Validate marker color name.

    Args:
        color: Marker color name
        field: Field name for error messages

    Returns:
        str: Validated marker color

    Raises:
        ValidationError: If validation fails
    """
    valid_colors = [c.value for c in MarkerColor]

    if color not in valid_colors:
        raise ValidationError(field, color, f"must be one of: {', '.join(valid_colors)}")

    return color


# ============================================================================
# Track Validators
# ============================================================================


def validate_track_type(track_type: str, field: str) -> str:
    """
    Validate track type (video/audio/subtitle).

    Args:
        track_type: Track type string
        field: Field name for error messages

    Returns:
        str: Validated track type

    Raises:
        ValidationError: If validation fails
    """
    valid_types = [t.value for t in TrackType]

    if track_type not in valid_types:
        raise ValidationError(field, track_type, f"must be one of: {', '.join(valid_types)}")

    return track_type


def validate_track_index(index: int, field: str) -> int:
    """
    Validate track index (1-based).

    Args:
        index: Track index
        field: Field name for error messages

    Returns:
        int: Validated track index

    Raises:
        ValidationError: If validation fails
    """
    return validate_int(index, field, min_value=1)


# ============================================================================
# Page Validators
# ============================================================================


def validate_page_type(page: str, field: str) -> str:
    """
    Validate Resolve page type.

    Args:
        page: Page type string
        field: Field name for error messages

    Returns:
        str: Validated page type

    Raises:
        ValidationError: If validation fails
    """
    valid_pages = [p.value for p in ResolvePageType]

    if page not in valid_pages:
        raise ValidationError(field, page, f"must be one of: {', '.join(valid_pages)}")

    return page


# ============================================================================
# List Validators
# ============================================================================


def validate_list(
    value: Any, field: str, min_length: int = 0, max_length: Optional[int] = None
) -> list:
    """
    Validate that value is a list with optional length constraints.

    Args:
        value: Value to validate
        field: Field name for error messages
        min_length: Minimum list length (default: 0)
        max_length: Maximum list length (optional)

    Returns:
        list: Validated list

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, list):
        raise ValidationError(field, value, "must be a list")

    if len(value) < min_length:
        raise ValidationError(field, value, f"must have at least {min_length} items")

    if max_length and len(value) > max_length:
        raise ValidationError(field, value, f"must have at most {max_length} items")

    return value


# ============================================================================
# Dictionary Validators
# ============================================================================


def validate_dict(value: Any, field: str, required_keys: Optional[List[str]] = None) -> dict:
    """
    Validate that value is a dictionary with optional required keys.

    Args:
        value: Value to validate
        field: Field name for error messages
        required_keys: List of required keys (optional)

    Returns:
        dict: Validated dictionary

    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, dict):
        raise ValidationError(field, value, "must be a dictionary")

    if required_keys:
        missing_keys = [key for key in required_keys if key not in value]
        if missing_keys:
            raise ValidationError(field, value, f"missing required keys: {', '.join(missing_keys)}")

    return value
