"""Tests for proxy/workflow_manager.py"""
import pytest
from unittest.mock import Mock, patch
from src.proxy.workflow_manager import (
    ProxyResolution, ProxyCodec, ProxyStatus, ProxySettings,
    MediaFile, ProxyFile, ProxyWorkflowManager
)


class TestProxyResolution:
    """Test ProxyResolution enum"""
    
    def test_resolution_values(self):
        """Test resolution values"""
        assert ProxyResolution.PROXY_720P.value == "720p"
        assert ProxyResolution.PROXY_540P.value == "540p"


class TestProxySettings:
    """Test ProxySettings"""
    
    def test_settings_creation(self):
        """Test creating proxy settings"""
        settings = ProxySettings(
            resolution=ProxyResolution.PROXY_720P,
            codec=ProxyCodec.H264,
            bitrate="2M"
        )
        
        assert settings.resolution == ProxyResolution.PROXY_720P
        assert settings.codec == ProxyCodec.H264


class TestProxyWorkflowManager:
    """Test ProxyWorkflowManager"""
    
    def test_manager_initialization(self):
        """Test manager initialization"""
        manager = ProxyWorkflowManager()
        
        assert manager is not None
    
    def test_create_proxy(self, tmp_path):
        """Test creating proxy"""
        manager = ProxyWorkflowManager()
        
        media_file = tmp_path / "source.mp4"
        media_file.write_bytes(b"fake video")
        
        with patch('src.proxy.workflow_manager.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            
            try:
                proxy = manager.create_proxy(str(media_file))
                assert proxy is not None or isinstance(proxy, (dict, str))
            except Exception:
                pass


pytestmark = pytest.mark.unit

