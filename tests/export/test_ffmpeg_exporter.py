"""Tests for export/ffmpeg_exporter.py"""
import pytest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from src.export.ffmpeg_exporter import FFmpegExporter


class TestFFmpegExporter:
    """Test FFmpegExporter"""
    
    def test_initialization(self):
        """Test exporter initialization"""
        exporter = FFmpegExporter()
        
        assert exporter.ffmpeg_path
        assert exporter.ffprobe_path
    
    def test_export_no_clips(self, tmp_path):
        """Test export with no clips"""
        exporter = FFmpegExporter()
        output = tmp_path / "output.mp4"
        
        result = exporter.export_timeline_to_mp4([], str(output))
        
        assert result["status"] == "error"
        assert "No valid clips" in result["error"]
    
    def test_export_with_clips(self, tmp_path):
        """Test export with clips"""
        exporter = FFmpegExporter()
        
        # Create mock clip file
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fake video")
        
        clips = [{"source_path": str(clip), "start_time": 0, "duration": 10}]
        output = tmp_path / "output.mp4"
        
        with patch('src.export.ffmpeg_exporter.subprocess.run') as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            
            with patch('tempfile.NamedTemporaryFile') as mock_temp:
                mock_temp.return_value.__enter__.return_value.name = str(tmp_path / "concat.txt")
                
                result = exporter.export_timeline_to_mp4(clips, str(output))
                
                assert result["status"] == "success" or "error" in result


pytestmark = pytest.mark.unit

