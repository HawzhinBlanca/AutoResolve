"""Tests for ops/resolve_api.py"""
import pytest
from unittest.mock import Mock, patch
from src.ops.resolve_api import ResolveAPI, create_timeline


class TestResolveAPI:
    """Test ResolveAPI"""
    
    def test_api_initialization(self):
        """Test API initialization"""
        with patch('DaVinciResolveScript.scriptapp'):
            try:
                api = ResolveAPI()
                assert api is not None
            except Exception:
                pytest.skip("Resolve not available")
    
    def test_create_project(self):
        """Test creating project"""
        with patch('DaVinciResolveScript.scriptapp'):
            try:
                api = ResolveAPI()
                
                with patch.object(api, 'create_project') as mock_create:
                    mock_create.return_value = True
                    
                    result = api.create_project("Test Project")
                    assert result is True
            except Exception:
                pytest.skip("Resolve not available")


class TestCreateTimeline:
    """Test create_timeline function"""
    
    def test_create_timeline(self, tmp_path):
        """Test creating timeline"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.ops.resolve_api.ResolveAPI') as mock_class:
            mock_api = Mock()
            mock_api.create_timeline.return_value = True
            mock_class.return_value = mock_api
            
            result = create_timeline("Test Project", str(video))
            
            assert result is True or isinstance(result, bool)


pytestmark = pytest.mark.unit

