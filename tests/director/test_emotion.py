"""Tests for director/emotion.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.director.emotion import (
    TensionProfile, _velocity, _rigidity, _proximity_change, _geo_mul, analyze_tension
)


class TestTensionProfile:
    """Test TensionProfile"""
    
    def test_tension_profile_creation(self):
        """Test creating tension profile"""
        profile = TensionProfile(
            peaks=[(5.0, 0.9)],
            valleys=[(10.0, 0.1)],
            sustained=[(15.0, 0.7)],
            curve=[(0.0, 0.5), (5.0, 0.9)]
        )
        
        assert len(profile.peaks) == 1
        assert len(profile.valleys) == 1
        assert len(profile.sustained) == 1


class TestHelperFunctions:
    """Test helper functions"""
    
    def test_velocity(self):
        """Test velocity calculation"""
        F = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
        
        vel = _velocity(F)
        
        assert 0.0 <= vel <= 1.0
    
    def test_velocity_empty(self):
        """Test velocity with empty input"""
        assert _velocity(None) == 0.0
        assert _velocity(np.array([])) == 0.0
    
    def test_rigidity(self):
        """Test rigidity calculation"""
        F = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])  # Low variance
        
        rigid = _rigidity(F)
        
        assert 0.0 <= rigid <= 1.0
    
    def test_rigidity_empty(self):
        """Test rigidity with empty input"""
        assert _rigidity(None) == 0.5
        assert _rigidity(np.array([[]])) == 0.5
    
    def test_proximity_change(self):
        """Test proximity change calculation"""
        F = np.array([[1, 2, 3], [4, 5, 6]])
        
        prox = _proximity_change(F)
        
        assert 0.0 <= prox <= 1.0
    
    def test_proximity_change_empty(self):
        """Test proximity change with empty input"""
        assert _proximity_change(None) == 0.5
    
    def test_geo_mul(self):
        """Test geometric mean"""
        vals = [0.5, 0.8, 0.6]
        weights = [1, 1, 1]
        
        result = _geo_mul(vals, weights)
        
        assert 0.0 < result < 1.0


class TestAnalyzeTension:
    """Test analyze_tension"""
    
    def test_analyze_tension(self, tmp_path):
        """Test analyzing tension"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.director.emotion.VJEPAEmbedder') as mock_class:
            mock_instance = Mock()
            mock_instance.embed_segments.return_value = ([], {})
            mock_class.return_value = mock_instance
            
            result = analyze_tension(str(video))
            
            assert isinstance(result, dict)


pytestmark = pytest.mark.unit

