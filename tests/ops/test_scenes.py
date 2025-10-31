"""Tests for ops/scenes.py"""
import pytest
from unittest.mock import Mock, patch
from src.ops.scenes import detect_scenes_from_video


class TestDetectScenesFromVideo:
    """Test scene detection"""
    
    def test_detect_scenes_invalid_file(self):
        """Test detecting scenes with invalid file"""
        with patch('cv2.VideoCapture') as mock_cap:
            mock_cap.return_value.isOpened.return_value = False
            
            cuts = detect_scenes_from_video("nonexistent.mp4")
            
            assert cuts == []
    
    def test_detect_scenes_zero_fps(self):
        """Test detecting scenes with zero FPS"""
        with patch('cv2.VideoCapture') as mock_cap:
            cap = Mock()
            cap.isOpened.return_value = True
            cap.get.return_value = 0.0
            mock_cap.return_value = cap
            
            cuts = detect_scenes_from_video("test.mp4")
            
            assert cuts == []
    
    def test_detect_scenes_with_frames(self):
        """Test detecting scenes with video frames"""
        with patch('cv2.VideoCapture') as mock_cap, \
             patch('cv2.cvtColor') as mock_cvt, \
             patch('cv2.calcHist') as mock_hist, \
             patch('cv2.normalize') as mock_norm, \
             patch('cv2.compareHist') as mock_compare:
            
            cap = Mock()
            cap.isOpened.return_value = True
            cap.get.return_value = 30.0  # 30 fps
            
            # Mock frame reading (2 frames)
            cap.read.side_effect = [
                (True, Mock()),  # First frame
                (True, Mock()),  # Second frame
                (False, None)    # End
            ]
            
            mock_cap.return_value = cap
            
            # Mock histogram calculations
            mock_hist.return_value = [[1.0] * 32] * 32
            mock_norm.return_value = None
            mock_compare.return_value = 0.5
            
            cuts = detect_scenes_from_video("test.mp4")
            
            # Should process frames
            assert cap.read.call_count >= 2


pytestmark = pytest.mark.unit

