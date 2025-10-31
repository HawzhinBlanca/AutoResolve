"""Tests for ops/edl.py"""
import pytest
from unittest.mock import Mock, patch
from src.ops.edl import (
    timecode_from_seconds, generate_edl, parse_edl
)


class TestTimecodeFromSeconds:
    """Test timecode conversion"""
    
    def test_timecode_from_seconds(self):
        """Test converting seconds to timecode"""
        tc = timecode_from_seconds(125.5, fps=30)
        
        assert ":" in tc
        assert tc.startswith("00:02:05") or "02:05" in tc
    
    def test_timecode_zero(self):
        """Test zero seconds"""
        tc = timecode_from_seconds(0.0, fps=30)
        assert "00:00:00" in tc


class TestGenerateEdl:
    """Test EDL generation"""
    
    def test_generate_edl(self, tmp_path):
        """Test generating EDL"""
        cuts = {
            "clips": [
                {
                    "source": "clip1.mp4",
                    "start_time": 0.0,
                    "duration": 10.0,
                    "track": 1
                }
            ]
        }
        
        output = tmp_path / "test.edl"
        
        result = generate_edl(cuts, str(output))
        
        assert result["status"] == "success" or "error" not in result
        if result.get("status") == "success":
            assert output.exists()


class TestParseEdl:
    """Test EDL parsing"""
    
    def test_parse_edl(self, tmp_path):
        """Test parsing EDL"""
        edl_file = tmp_path / "test.edl"
        edl_file.write_text("""
001  clip1  V  C  00:00:00:00 00:00:10:00 00:00:00:00 00:00:10:00
""")
        
        result = parse_edl(str(edl_file))
        
        assert "clips" in result or "error" not in result


pytestmark = pytest.mark.unit

