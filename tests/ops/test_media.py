"""
Comprehensive tests for ops/media.py
Tests media operations: audio extraction, concatenation, remuxing, info extraction
"""

import pytest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.ops.media import (
    extract_audio,
    concatenate_clips,
    remux_media,
    get_media_info,
    safe_codec_defaults
)


class TestExtractAudio:
    """Test audio extraction"""
    
    @pytest.fixture
    def mock_video(self, tmp_path):
        """Create mock video file"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        return str(video)
    
    def test_extract_audio_creates_output_path(self, mock_video, tmp_path):
        """Test extract_audio creates output path if not provided"""
        with patch('src.ops.media.subprocess.run') as mock_run:
            # Mock successful ffmpeg execution
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            # Mock ffprobe
            probe_result = MagicMock()
            probe_result.returncode = 0
            probe_result.stdout = json.dumps({"format": {"duration": "10.5"}})
            mock_run.side_effect = [mock_run.return_value, probe_result]
            
            result = extract_audio(mock_video)
            
            # Should create default output path (.wav)
            assert result["success"]
            assert result["path"].endswith(".wav")
    
    def test_extract_audio_with_custom_output(self, mock_video, tmp_path):
        """Test extract_audio with custom output path"""
        output = tmp_path / "custom.mp3"
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            probe_result = MagicMock()
            probe_result.returncode = 0
            probe_result.stdout = json.dumps({"format": {"duration": "5.0"}})
            mock_run.side_effect = [mock_run.return_value, probe_result]
            
            result = extract_audio(mock_video, output_path=str(output), format="mp3")
            
            assert result["success"]
            assert result["path"] == str(output)
            assert result["format"] == "mp3"
    
    def test_extract_audio_ffmpeg_error(self, mock_video):
        """Test extract_audio handles ffmpeg errors"""
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 1
            mock_run.return_value.stderr = "FFmpeg error"
            
            result = extract_audio(mock_video)
            
            assert not result["success"]
            assert "error" in result
    
    def test_extract_audio_formats(self, mock_video):
        """Test extract_audio with different formats"""
        formats = ["wav", "mp3", "aac"]
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            probe_result = MagicMock()
            probe_result.returncode = 0
            probe_result.stdout = json.dumps({"format": {"duration": "10.0"}})
            mock_run.side_effect = [mock_run.return_value, probe_result] * len(formats)
            
            for fmt in formats:
                result = extract_audio(mock_video, format=fmt)
                assert result["success"]
                assert result["format"] == fmt


class TestConcatenateClips:
    """Test clip concatenation"""
    
    @pytest.fixture
    def mock_clips(self, tmp_path):
        """Create mock clip files"""
        clips = []
        for i in range(3):
            clip = tmp_path / f"clip{i}.mp4"
            clip.write_bytes(b"fake video")
            clips.append(str(clip))
        return clips
    
    def test_concatenate_clips(self, mock_clips, tmp_path):
        """Test concatenating clips"""
        output = tmp_path / "output.mp4"
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            with patch('tempfile.NamedTemporaryFile') as mock_temp:
                mock_temp.return_value.__enter__.return_value.name = str(tmp_path / "concat.txt")
                
                result = concatenate_clips(mock_clips, str(output))
                
                assert result["success"]
                assert result["path"] == str(output)
    
    def test_concatenate_clips_with_codec(self, mock_clips, tmp_path):
        """Test concatenate with re-encoding codec"""
        output = tmp_path / "output.mp4"
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            
            result = concatenate_clips(mock_clips, str(output), codec="libx264")
            
            assert result["success"]


class TestRemuxMedia:
    """Test media remuxing"""
    
    @pytest.fixture
    def mock_files(self, tmp_path):
        """Create mock video and audio files"""
        video = tmp_path / "video.mp4"
        audio = tmp_path / "audio.wav"
        video.write_bytes(b"fake video")
        audio.write_bytes(b"fake audio")
        return str(video), str(audio)
    
    def test_remux_media(self, mock_files, tmp_path):
        """Test remuxing video and audio"""
        video_path, audio_path = mock_files
        output = tmp_path / "output.mp4"
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            result = remux_media(video_path, audio_path, str(output))
            
            assert result["success"]
    
    def test_remux_media_with_offset(self, mock_files, tmp_path):
        """Test remuxing with audio offset"""
        video_path, audio_path = mock_files
        output = tmp_path / "output.mp4"
        
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            
            result = remux_media(video_path, audio_path, str(output), offset=1.5)
            
            assert result["success"]


class TestGetMediaInfo:
    """Test media info extraction"""
    
    @pytest.fixture
    def mock_media(self, tmp_path):
        """Create mock media file"""
        media = tmp_path / "test.mp4"
        media.write_bytes(b"fake media")
        return str(media)
    
    def test_get_media_info(self, mock_media):
        """Test getting media info"""
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = json.dumps({
                "format": {
                    "duration": "10.5",
                    "size": "1000000"
                },
                "streams": [
                    {"codec_type": "video", "width": 1920, "height": 1080}
                ]
            })
            
            info = get_media_info(mock_media)
            
            assert "duration" in info or "error" not in info
    
    def test_get_media_info_error(self, mock_media):
        """Test get_media_info handles errors"""
        with patch('src.ops.media.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 1
            mock_run.return_value.stderr = "FFprobe error"
            
            info = get_media_info(mock_media)
            
            assert "error" in info or info == {}


class TestSafeCodecDefaults:
    """Test codec defaults"""
    
    def test_safe_codec_defaults(self):
        """Test safe codec defaults"""
        defaults = safe_codec_defaults()
        
        assert isinstance(defaults, dict)
        assert len(defaults) > 0


# Pytest configuration
pytestmark = pytest.mark.unit

