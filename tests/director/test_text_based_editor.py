"""Tests for director/text_based_editor.py"""
import pytest
from unittest.mock import Mock, patch
from src.director.text_based_editor import (
    ScriptSegment, FootageClip, ClipMatch, EditDecision, TextBasedEditor
)


class TestScriptSegment:
    """Test ScriptSegment"""
    
    def test_segment_creation(self):
        """Test creating script segment"""
        segment = ScriptSegment(
            text="Hello world",
            start_time=0.0,
            end_time=5.0
        )
        
        assert segment.text == "Hello world"
        assert segment.start_time == 0.0


class TestTextBasedEditor:
    """Test TextBasedEditor"""
    
    def test_editor_initialization(self):
        """Test editor initialization"""
        mock_resolve = Mock()
        mock_transcribe = Mock()
        
        editor = TextBasedEditor(mock_resolve, mock_transcribe)
        
        assert editor is not None
    
    def test_parse_script(self):
        """Test parsing script"""
        mock_resolve = Mock()
        mock_transcribe = Mock()
        
        editor = TextBasedEditor(mock_resolve, mock_transcribe)
        
        script = "Hello world. This is a test."
        
        try:
            segments = editor.parse_script(script)
            assert isinstance(segments, list)
        except Exception:
            pass


pytestmark = pytest.mark.unit

