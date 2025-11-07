"""Tests for ai/smart_reframe.py"""

from unittest.mock import Mock

import numpy as np
import pytest

import src.ai.smart_reframe as smart_reframe
from src.ai.smart_reframe import (
    AspectRatio,
    CropBoxBuilder,
    CropDimensionsCalculator,
    CropMotionSmoother,
    CropPositionCalculator,
    FrameReframer,
    FramingBox,
    PlatformPresets,
    SmartReframe,
)


class TestAspectRatio:
    """Test AspectRatio enum"""

    def test_aspect_ratio_values(self):
        """Test aspect ratio values"""
        assert AspectRatio.LANDSCAPE.value == "16:9"
        assert AspectRatio.PORTRAIT.value == "9:16"


class TestFramingBox:
    """Test FramingBox"""

    def test_framing_box_creation(self):
        """Test creating framing box"""
        box = FramingBox(x=100, y=200, width=800, height=600, confidence=0.8, has_face=False)

        assert box.x == 100
        assert box.y == 200
        assert box.width == 800
        assert box.height == 600


class TestSmartReframe:
    """Test SmartReframe"""

    def test_reframe_initialization(self):
        """Test reframe initialization"""
        mock_resolve = Mock()

        reframe = SmartReframe(mock_resolve)

        assert reframe is not None


class TestCropCalculations:
    def test_crop_dimensions_apply_safe_zone(self):
        width, height = CropDimensionsCalculator.calculate(
            1920, 1080, 9 / 16, safe_zone_percent=0.1
        )
        assert width < 1080  # Safe zone reduces width
        assert height == 1080 - int(1080 * 0.1) * 2 or height < 1080

    def test_crop_position_with_faces_portrait(self):
        crop_x, crop_y = CropPositionCalculator.calculate_with_faces(
            frame_width=1920,
            frame_height=1080,
            crop_width=720,
            crop_height=1280,
            face_center=(960, 540),
            target_aspect=AspectRatio.PORTRAIT,
        )
        assert crop_x == 600  # centered horizontally
        assert crop_y <= 540  # portrait bias to upper third


class TestCropBoxBuilder:
    def test_build_with_face_detector(self):
        class StubFaceDetector:
            def is_available(self):
                return True

            def detect(self, frame):
                return [(900, 400, 200, 200)]

        builder = CropBoxBuilder(StubFaceDetector())
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        box = builder.build(1920, 1080, AspectRatio.SQUARE, frame, safe_zone_percent=0.0)

        assert box.has_face is True
        assert box.face_positions == [(1000, 500)]
        assert box.confidence == pytest.approx(0.9)


class TestCropMotionSmoother:
    def test_smoothing_blends_positions(self):
        current = FramingBox(x=100, y=50, width=200, height=200, confidence=0.8, has_face=True)
        history = [
            FramingBox(x=120, y=60, width=200, height=200, confidence=0.8, has_face=True),
            FramingBox(x=140, y=80, width=200, height=200, confidence=0.8, has_face=True),
        ]

        smoothed = CropMotionSmoother.smooth(current, history, smoothing_factor=0.5)

        assert current.x < smoothed.x < 120
        assert current.y < smoothed.y < 70


class TestFrameReframer:
    def test_reframe_resizes_to_target(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        box = FramingBox(x=0, y=0, width=1920, height=1080, confidence=0.5, has_face=False)

        resized_shape = (720, 1280, 3)

        smart_reframe.cv2.resize.side_effect = lambda img, size, interpolation: np.zeros(
            (size[1], size[0], 3), dtype=np.uint8
        )

        result = FrameReframer.reframe(frame, box, AspectRatio.PORTRAIT)
        smart_reframe.cv2.resize.side_effect = None

        assert result.shape == (1920, 1080, 3)


class TestPlatformPresets:
    def test_platform_resolution_mapping(self):
        assert PlatformPresets.get("tiktok") == AspectRatio.PORTRAIT
        assert PlatformPresets.is_valid("unknown") is False


pytestmark = pytest.mark.unit
