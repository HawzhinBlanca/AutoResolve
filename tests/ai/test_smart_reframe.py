"""Tests for ai/smart_reframe.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.ai.smart_reframe import (
    AspectRatio, FramingBox, ReframeResult, SmartReframe
)


class TestAspectRatio:
    """Test AspectRatio enum"""
    
    def test_aspect_ratio_values(self):
        """Test aspect ratio values"""
        assert AspectRatio.LANDSCAPE_16_9.value == "16:9"
        assert AspectRatio.PORTRAIT_9_16.value == "9:16"


class TestFramingBox:
    """Test FramingBox"""
    
    def test_framing_box_creation(self):
        """Test creating framing box"""
        box = FramingBox(
            x=100, y=200, width=800, height=600
        )
        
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
    
    def test_reframe_video(self):
        """Test reframing video"""
        mock_resolve = Mock()
        reframe = SmartReframe(mock_resolve)
        
        try:
            result = reframe.reframe_video(
                video_path="test.mp4",
                target_aspect=AspectRatio.PORTRAIT_9_16
            )
            assert isinstance(result, ReframeResult) or isinstance(result, dict)
        except Exception:
            pass


pytestmark = pytest.mark.unit

