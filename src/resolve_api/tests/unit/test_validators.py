"""
Unit tests for core validators.
"""

from pathlib import Path

import pytest

from src.resolve_api.core.exceptions import ValidationError
from src.resolve_api.core.validators import (
    validate_bool,
    validate_dict,
    validate_directory,
    validate_file,
    validate_float,
    validate_frame_rate,
    validate_int,
    validate_list,
    validate_marker_color,
    validate_page_type,
    validate_path,
    validate_resolution,
    validate_rgb_color,
    validate_string,
    validate_timecode,
    validate_track_index,
    validate_track_type,
)


class TestStringValidator:
    """Tests for validate_string"""

    def test_valid_string(self):
        """Test validating a valid string"""
        result = validate_string("test", "field")
        assert result == "test"

    def test_empty_string_fails(self):
        """Test that empty string fails by default"""
        with pytest.raises(ValidationError) as exc_info:
            validate_string("", "field")
        assert "at least 1 characters" in str(exc_info.value)

    def test_min_length(self):
        """Test minimum length validation"""
        result = validate_string("test", "field", min_length=3)
        assert result == "test"

        with pytest.raises(ValidationError):
            validate_string("ab", "field", min_length=3)

    def test_max_length(self):
        """Test maximum length validation"""
        result = validate_string("test", "field", max_length=5)
        assert result == "test"

        with pytest.raises(ValidationError):
            validate_string("toolong", "field", max_length=5)

    def test_non_string_fails(self):
        """Test that non-string fails"""
        with pytest.raises(ValidationError) as exc_info:
            validate_string(123, "field")
        assert "must be a string" in str(exc_info.value)


class TestIntValidator:
    """Tests for validate_int"""

    def test_valid_int(self):
        """Test validating a valid integer"""
        result = validate_int(42, "field")
        assert result == 42

    def test_min_value(self):
        """Test minimum value validation"""
        result = validate_int(10, "field", min_value=5)
        assert result == 10

        with pytest.raises(ValidationError):
            validate_int(3, "field", min_value=5)

    def test_max_value(self):
        """Test maximum value validation"""
        result = validate_int(10, "field", max_value=20)
        assert result == 10

        with pytest.raises(ValidationError):
            validate_int(25, "field", max_value=20)

    def test_non_int_fails(self):
        """Test that non-integer fails"""
        with pytest.raises(ValidationError):
            validate_int("42", "field")


class TestFloatValidator:
    """Tests for validate_float"""

    def test_valid_float(self):
        """Test validating a valid float"""
        result = validate_float(3.14, "field")
        assert result == 3.14

    def test_int_accepted(self):
        """Test that integers are accepted and converted"""
        result = validate_float(42, "field")
        assert result == 42.0
        assert isinstance(result, float)

    def test_min_value(self):
        """Test minimum value validation"""
        result = validate_float(10.5, "field", min_value=5.0)
        assert result == 10.5

        with pytest.raises(ValidationError):
            validate_float(3.0, "field", min_value=5.0)

    def test_max_value(self):
        """Test maximum value validation"""
        result = validate_float(10.5, "field", max_value=20.0)
        assert result == 10.5

        with pytest.raises(ValidationError):
            validate_float(25.0, "field", max_value=20.0)


class TestBoolValidator:
    """Tests for validate_bool"""

    def test_valid_bool(self):
        """Test validating valid booleans"""
        assert validate_bool(True, "field") is True
        assert validate_bool(False, "field") is False

    def test_non_bool_fails(self):
        """Test that non-boolean fails"""
        with pytest.raises(ValidationError):
            validate_bool(1, "field")

        with pytest.raises(ValidationError):
            validate_bool("true", "field")


class TestTimecodeValidator:
    """Tests for validate_timecode"""

    def test_valid_timecode_string(self):
        """Test validating valid timecode strings"""
        result = validate_timecode("01:00:00:00", "field")
        assert result == "01:00:00:00"

        result = validate_timecode("00:05:30:15", "field")
        assert result == "00:05:30:15"

    def test_frame_number(self):
        """Test validating frame numbers"""
        result = validate_timecode(100, "field")
        assert result == "100"

        result = validate_timecode(0, "field")
        assert result == "0"

    def test_negative_frame_fails(self):
        """Test that negative frame number fails"""
        with pytest.raises(ValidationError):
            validate_timecode(-1, "field")

    def test_invalid_format_fails(self):
        """Test that invalid timecode format fails"""
        with pytest.raises(ValidationError):
            validate_timecode("01:00:00", "field")

        with pytest.raises(ValidationError):
            validate_timecode("invalid", "field")


class TestFrameRateValidator:
    """Tests for validate_frame_rate"""

    def test_valid_frame_rate_float(self):
        """Test validating float frame rate"""
        result = validate_frame_rate(29.97, "field")
        assert result == "29.97"

    def test_valid_frame_rate_int(self):
        """Test validating integer frame rate"""
        result = validate_frame_rate(24, "field")
        assert result == "24"

    def test_valid_frame_rate_string(self):
        """Test validating string frame rate"""
        result = validate_frame_rate("23.976", "field")
        assert result == "23.976"

    def test_zero_fails(self):
        """Test that zero frame rate fails"""
        with pytest.raises(ValidationError):
            validate_frame_rate(0, "field")

    def test_negative_fails(self):
        """Test that negative frame rate fails"""
        with pytest.raises(ValidationError):
            validate_frame_rate(-24, "field")


class TestResolutionValidator:
    """Tests for validate_resolution"""

    def test_valid_resolution(self):
        """Test validating valid resolutions"""
        result = validate_resolution((1920, 1080), "field")
        assert result == (1920, 1080)

        result = validate_resolution((3840, 2160), "field")
        assert result == (3840, 2160)

    def test_list_accepted(self):
        """Test that list is accepted"""
        result = validate_resolution([1920, 1080], "field")
        assert result == (1920, 1080)

    def test_wrong_length_fails(self):
        """Test that wrong length fails"""
        with pytest.raises(ValidationError):
            validate_resolution((1920,), "field")

        with pytest.raises(ValidationError):
            validate_resolution((1920, 1080, 24), "field")

    def test_non_int_fails(self):
        """Test that non-integer values fail"""
        with pytest.raises(ValidationError):
            validate_resolution((1920.0, 1080.0), "field")

    def test_negative_fails(self):
        """Test that negative values fail"""
        with pytest.raises(ValidationError):
            validate_resolution((1920, -1080), "field")


class TestRGBColorValidator:
    """Tests for validate_rgb_color"""

    def test_valid_rgb(self):
        """Test validating valid RGB colors"""
        result = validate_rgb_color((1.0, 0.5, 0.0), "field")
        assert result == (1.0, 0.5, 0.0)

        result = validate_rgb_color((0.0, 0.0, 0.0), "field")
        assert result == (0.0, 0.0, 0.0)

    def test_list_accepted(self):
        """Test that list is accepted"""
        result = validate_rgb_color([1.0, 0.5, 0.0], "field")
        assert result == (1.0, 0.5, 0.0)

    def test_wrong_length_fails(self):
        """Test that wrong length fails"""
        with pytest.raises(ValidationError):
            validate_rgb_color((1.0, 0.5), "field")

    def test_out_of_range_fails(self):
        """Test that values outside 0.0-1.0 fail"""
        with pytest.raises(ValidationError):
            validate_rgb_color((1.5, 0.5, 0.0), "field")

        with pytest.raises(ValidationError):
            validate_rgb_color((1.0, -0.1, 0.0), "field")


class TestMarkerColorValidator:
    """Tests for validate_marker_color"""

    def test_valid_marker_colors(self):
        """Test validating valid marker colors"""
        valid_colors = ["Blue", "Red", "Green", "Yellow", "Pink", "Purple"]

        for color in valid_colors:
            result = validate_marker_color(color, "field")
            assert result == color

    def test_invalid_color_fails(self):
        """Test that invalid color fails"""
        with pytest.raises(ValidationError):
            validate_marker_color("Orange", "field")


class TestTrackTypeValidator:
    """Tests for validate_track_type"""

    def test_valid_track_types(self):
        """Test validating valid track types"""
        for track_type in ["video", "audio", "subtitle"]:
            result = validate_track_type(track_type, "field")
            assert result == track_type

    def test_invalid_track_type_fails(self):
        """Test that invalid track type fails"""
        with pytest.raises(ValidationError):
            validate_track_type("data", "field")


class TestTrackIndexValidator:
    """Tests for validate_track_index"""

    def test_valid_track_index(self):
        """Test validating valid track indices"""
        result = validate_track_index(1, "field")
        assert result == 1

        result = validate_track_index(10, "field")
        assert result == 10

    def test_zero_fails(self):
        """Test that zero fails (1-based indexing)"""
        with pytest.raises(ValidationError):
            validate_track_index(0, "field")

    def test_negative_fails(self):
        """Test that negative fails"""
        with pytest.raises(ValidationError):
            validate_track_index(-1, "field")


class TestPageTypeValidator:
    """Tests for validate_page_type"""

    def test_valid_page_types(self):
        """Test validating valid page types"""
        valid_pages = ["media", "cut", "edit", "fusion", "color", "fairlight", "deliver"]

        for page in valid_pages:
            result = validate_page_type(page, "field")
            assert result == page

    def test_invalid_page_fails(self):
        """Test that invalid page fails"""
        with pytest.raises(ValidationError):
            validate_page_type("unknown", "field")


class TestListValidator:
    """Tests for validate_list"""

    def test_valid_list(self):
        """Test validating valid lists"""
        result = validate_list([1, 2, 3], "field")
        assert result == [1, 2, 3]

    def test_min_length(self):
        """Test minimum length validation"""
        result = validate_list([1, 2, 3], "field", min_length=2)
        assert result == [1, 2, 3]

        with pytest.raises(ValidationError):
            validate_list([1], "field", min_length=2)

    def test_max_length(self):
        """Test maximum length validation"""
        result = validate_list([1, 2], "field", max_length=3)
        assert result == [1, 2]

        with pytest.raises(ValidationError):
            validate_list([1, 2, 3, 4], "field", max_length=3)

    def test_non_list_fails(self):
        """Test that non-list fails"""
        with pytest.raises(ValidationError):
            validate_list((1, 2, 3), "field")


class TestDictValidator:
    """Tests for validate_dict"""

    def test_valid_dict(self):
        """Test validating valid dictionaries"""
        result = validate_dict({"a": 1, "b": 2}, "field")
        assert result == {"a": 1, "b": 2}

    def test_required_keys(self):
        """Test required keys validation"""
        result = validate_dict({"name": "test", "value": 123}, "field", required_keys=["name"])
        assert result == {"name": "test", "value": 123}

        with pytest.raises(ValidationError) as exc_info:
            validate_dict({"value": 123}, "field", required_keys=["name"])
        assert "missing required keys: name" in str(exc_info.value)

    def test_non_dict_fails(self):
        """Test that non-dictionary fails"""
        with pytest.raises(ValidationError):
            validate_dict([("a", 1)], "field")
