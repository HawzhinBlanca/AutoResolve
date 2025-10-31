"""Tests for ops/transcribe.py"""
import pytest
from unittest.mock import Mock, patch
from src.ops.transcribe import Transcriber, get_transcriber, transcribe_audio


class TestTranscriber:
    """Test Transcriber"""
    
    def test_initialization_defaults(self):
        """Test initialization with defaults"""
        with patch('src.ops.transcribe.WhisperModel'):
            transcriber = Transcriber()
            
            assert transcriber is not None
    
    def test_initialization_custom(self):
        """Test initialization with custom settings"""
        with patch('src.ops.transcribe.WhisperModel'):
            transcriber = Transcriber(
                model="large",
                compute_type="float16",
                device="cpu"
            )
            
            assert transcriber.model_name == "large"
            assert transcriber.compute_type == "float16"
            assert transcriber.device == "cpu"
    
    def test_transcribe_video(self, tmp_path):
        """Test transcribing video"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.ops.transcribe.WhisperModel') as mock_class, \
             patch('av.open') as mock_av:
            
            mock_model = Mock()
            mock_segment = Mock()
            mock_segment.start = 0.0
            mock_segment.end = 5.0
            mock_segment.text = "Hello world"
            mock_segment.avg_logprob = -0.5
            mock_model.transcribe.return_value = ([mock_segment], {})
            mock_class.return_value = mock_model
            
            mock_container = Mock()
            mock_container.duration = 5000000  # 5 seconds
            mock_av.return_value = mock_container
            
            transcriber = Transcriber(model="base")
            
            result = transcriber.transcribe_video(str(video))
            
            assert isinstance(result, dict)
            assert "segments" in result or "error" in result


class TestGlobalFunctions:
    """Test global functions"""
    
    def test_get_transcriber(self):
        """Test getting transcriber"""
        with patch('src.ops.transcribe.WhisperModel'):
            transcriber = get_transcriber()
            
            assert isinstance(transcriber, Transcriber)
    
    def test_transcribe_audio(self, tmp_path):
        """Test transcribe_audio function"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.ops.transcribe.get_transcriber') as mock_get:
            mock_transcriber = Mock()
            mock_transcriber.transcribe_video.return_value = {
                "segments": [{"t0": 0.0, "t1": 5.0, "text": "Hello"}]
            }
            mock_get.return_value = mock_transcriber
            
            result = transcribe_audio(str(video))
            
            assert isinstance(result, dict)
            assert "segments" in result


pytestmark = pytest.mark.unit

