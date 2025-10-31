"""Tests for scoring/broll_quality.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.scoring.broll_quality import VideoQualityAnalyzer


class TestVideoQualityAnalyzer:
    """Test VideoQualityAnalyzer"""
    
    def test_initialization(self):
        """Test analyzer initialization"""
        analyzer = VideoQualityAnalyzer()
        
        assert analyzer.device in ["cuda", "mps", "cpu"]
    
    def test_calculate_sharpness(self):
        """Test calculating sharpness"""
        analyzer = VideoQualityAnalyzer()
        
        # Create test frame (sharp edge)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[50:60, :] = 255  # Sharp edge
        
        sharpness = analyzer.calculate_sharpness(frame)
        
        assert 0.0 <= sharpness <= 1.0
        assert sharpness > 0.1  # Should detect edge
    
    def test_calculate_sharpness_gray(self):
        """Test calculating sharpness on grayscale"""
        analyzer = VideoQualityAnalyzer()
        
        frame = np.zeros((100, 100), dtype=np.uint8)
        frame[50:60, :] = 255
        
        sharpness = analyzer.calculate_sharpness(frame)
        
        assert 0.0 <= sharpness <= 1.0
    
    def test_calculate_motion_stability(self):
        """Test calculating motion stability"""
        analyzer = VideoQualityAnalyzer()
        
        # Create stable frames (same content)
        frames = [
            np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(5)
        ]
        
        stability = analyzer.calculate_motion_stability(frames)
        
        assert 0.0 <= stability <= 1.0
    
    def test_calculate_motion_stability_single_frame(self):
        """Test motion stability with single frame"""
        analyzer = VideoQualityAnalyzer()
        
        frames = [np.zeros((100, 100, 3), dtype=np.uint8)]
        
        stability = analyzer.calculate_motion_stability(frames)
        
        assert stability == 0.5  # Default for single frame


pytestmark = pytest.mark.unit

