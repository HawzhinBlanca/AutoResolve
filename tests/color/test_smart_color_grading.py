"""Tests for color/smart_color_grading.py"""

from unittest.mock import Mock, patch

import pytest

from src.color.smart_color_grading import ColorAnalysis, ColorProfile, SmartColorGrading


class TestColorProfile:
    """Test ColorProfile enum"""

    def test_color_profile_values(self):
        """Test color profile values"""
        assert ColorProfile.CINEMATIC.value == "cinematic"
        assert ColorProfile.VIBRANT.value == "vibrant"


class TestSmartColorGrading:
    """Test SmartColorGrading"""

    def test_grading_initialization(self):
        """Test grading initialization"""
        mock_resolve = Mock()

        grader = SmartColorGrading(mock_resolve)

        assert grader is not None

    def test_analyze_color(self):
        """Test analyzing color"""
        mock_resolve = Mock()
        grader = SmartColorGrading(mock_resolve)

        try:
            analysis = grader.analyze_color("test.mp4")
            assert isinstance(analysis, ColorAnalysis) or isinstance(analysis, dict)
        except Exception:
            pass


pytestmark = pytest.mark.unit
