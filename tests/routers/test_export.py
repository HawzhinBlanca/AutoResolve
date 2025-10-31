"""Tests for routers/export.py"""
import pytest
from unittest.mock import Mock, patch
from src.routers.export import (
    TimelineClip, Timeline, ExportResponse
)


class TestTimelineClip:
    """Test TimelineClip model"""
    
    def test_clip_creation(self):
        """Test creating timeline clip"""
        clip = TimelineClip(
            clip_id="clip_1",
            track_index=0,
            start_time=0.0,
            duration=10.0,
            source_path="/test/video.mp4"
        )
        
        assert clip.clip_id == "clip_1"
        assert clip.track_index == 0
        assert clip.start_time == 0.0


class TestTimeline:
    """Test Timeline model"""
    
    def test_timeline_creation(self):
        """Test creating timeline"""
        timeline = Timeline(
            name="Test Timeline",
            clips=[]
        )
        
        assert timeline.name == "Test Timeline"
        assert len(timeline.clips) == 0


pytestmark = pytest.mark.unit

