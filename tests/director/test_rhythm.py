"""Tests for director/rhythm.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.director.rhythm import PaceEvents, _velocity_curve, _merge, detect_pace


class TestPaceEvents:
    """Test PaceEvents"""
    
    def test_pace_events_creation(self):
        """Test creating pace events"""
        events = PaceEvents(
            changes=[(5.0, 0.9)],
            peaks=[(10.0, 0.8)],
            valleys=[(15.0, 0.2)],
            curve=[(0.0, 0.5)]
        )
        
        assert len(events.changes) == 1
        assert len(events.peaks) == 1


class TestVelocityCurve:
    """Test velocity curve"""
    
    def test_velocity_curve(self):
        """Test calculating velocity curve"""
        frame_cls = np.array([[1, 2], [2, 3], [3, 4]])
        
        curve = _velocity_curve(frame_cls)
        
        assert len(curve) > 0
    
    def test_velocity_curve_empty(self):
        """Test velocity curve with empty input"""
        assert len(_velocity_curve(None)) == 1


class TestMerge:
    """Test merge function"""
    
    def test_merge_intervals(self):
        """Test merging nearby intervals"""
        points = [(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)]
        
        merged = _merge(points, gap=0.4)
        
        assert len(merged) <= len(points)
    
    def test_merge_empty(self):
        """Test merge with empty input"""
        assert _merge([]) == []


class TestDetectPace:
    """Test detect_pace"""
    
    def test_detect_pace(self, tmp_path):
        """Test detecting pace"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.director.rhythm.VJEPAEmbedder') as mock_class:
            mock_instance = Mock()
            mock_instance.embed_segments.return_value = ([], {})
            mock_class.return_value = mock_instance
            
            result = detect_pace(str(video))
            
            assert isinstance(result, dict)


pytestmark = pytest.mark.unit
