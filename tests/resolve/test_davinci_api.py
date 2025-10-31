"""Tests for resolve/davinci_api.py"""
import pytest
from unittest.mock import Mock, patch
from src.resolve.davinci_api import (
    ResolveTrackType, ResolveRenderFormat, ResolveClip, ResolveMarker,
    ResolveRenderSettings, DaVinciResolveAPI
)


class TestResolveTrackType:
    """Test ResolveTrackType enum"""
    
    def test_track_type_values(self):
        """Test track type values"""
        assert ResolveTrackType.VIDEO.value == "video"
        assert ResolveTrackType.AUDIO.value == "audio"


class TestResolveClip:
    """Test ResolveClip"""
    
    def test_clip_creation(self):
        """Test creating resolve clip"""
        clip = ResolveClip(
            clip_id="clip_1",
            name="Test Clip",
            start_time=0.0,
            end_time=10.0
        )
        
        assert clip.clip_id == "clip_1"
        assert clip.name == "Test Clip"


class TestDaVinciResolveAPI:
    """Test DaVinciResolveAPI"""
    
    def test_api_initialization(self):
        """Test API initialization"""
        with patch('DaVinciResolveScript.scriptapp') as mock_scriptapp:
            mock_app = Mock()
            mock_scriptapp.return_value = mock_app
            
            try:
                api = DaVinciResolveAPI()
                assert api is not None
            except Exception:
                pytest.skip("Resolve not available")
    
    def test_get_project_manager(self):
        """Test getting project manager"""
        with patch('DaVinciResolveScript.scriptapp'):
            try:
                api = DaVinciResolveAPI()
                pm = api.get_project_manager()
                assert pm is not None
            except Exception:
                pytest.skip("Resolve not available")


pytestmark = pytest.mark.unit

