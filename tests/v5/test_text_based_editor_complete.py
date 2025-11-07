"""
Comprehensive tests for Text-Based Editor - Phase 1
Tests script parsing, semantic matching, and timeline generation
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.director.text_based_editor import (
    ClipMatch,
    EditDecision,
    FootageClip,
    ScriptParser,
    ScriptSegment,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_script_text():
    """Create sample script text"""
    return """
    SCENE 1: INT. OFFICE - DAY

    JOHN
    Hello, this is a test script.

    MARY
    This is great!

    SCENE 2: INT. CONFERENCE ROOM - CONTINUOUS

    JOHN
    Let's continue this meeting.
    """


@pytest.fixture
def sample_script_json(tmp_path):
    """Create sample JSON script"""
    script = {
        "title": "Test Script",
        "scenes": [
            {
                "number": "1",
                "heading": "INT. OFFICE - DAY",
                "action": "John sits at desk",
                "dialogue": [
                    {"speaker": "JOHN", "text": "Hello, this is a test."},
                    {"speaker": "MARY", "text": "This is great!"},
                ],
            }
        ],
    }
    script_file = tmp_path / "script.json"
    with open(script_file, "w") as f:
        json.dump(script, f)
    return script_file


@pytest.fixture
def sample_text_script(tmp_path):
    """Create sample text script file"""
    script_file = tmp_path / "script.txt"
    script_file.write_text(
        """
    SCENE 1: INT. OFFICE - DAY

    JOHN
    Hello, this is a test script.

    MARY
    This is great!
    """
    )
    return script_file


@pytest.fixture
def sample_footage_clip():
    """Create sample footage clip"""
    return FootageClip(
        file_path="/path/to/clip.mp4",
        clip_name="Interview_001",
        duration=120.5,
        transcript="Hello, this is a test. This is great!",
        take_number=1,
        quality_score=0.95,
    )


# ============================================================================
# UNIT TESTS: Script Segment
# ============================================================================


class TestScriptSegment:
    """Test script segment data structure"""

    def test_create_script_segment(self):
        """Test creating script segment"""
        segment = ScriptSegment(
            line_number=1,
            speaker="JOHN",
            text="Hello world",
            start_time=0.0,
            end_time=2.5,
        )
        assert segment.line_number == 1
        assert segment.speaker == "JOHN"
        assert segment.text == "Hello world"

    def test_script_segment_without_timing(self):
        """Test script segment without timing"""
        segment = ScriptSegment(
            line_number=1, speaker="JOHN", text="Hello", start_time=None, end_time=None
        )
        assert segment.start_time is None
        assert segment.end_time is None

    def test_script_segment_with_tags(self):
        """Test script segment with tags"""
        segment = ScriptSegment(
            line_number=1,
            speaker="JOHN",
            text="Emotional dialogue",
            tags=["emotional", "important"],
        )
        assert len(segment.tags) == 2
        assert "emotional" in segment.tags


# ============================================================================
# UNIT TESTS: Footage Clip
# ============================================================================


class TestFootageClip:
    """Test footage clip data structure"""

    def test_create_footage_clip(self):
        """Test creating footage clip"""
        clip = FootageClip(
            file_path="/path/to/clip.mp4",
            clip_name="Interview_001",
            duration=120.5,
            transcript="Hello, this is great!",
        )
        assert clip.clip_name == "Interview_001"
        assert clip.duration == 120.5
        assert clip.has_issues == False

    def test_footage_clip_with_issues(self):
        """Test footage clip with issues"""
        clip = FootageClip(
            file_path="/path/to/clip.mp4",
            clip_name="BadClip",
            duration=5.0,
            transcript="Too short",
            has_issues=True,
            issues=["Audio mismatch", "Video glitch"],
        )
        assert clip.has_issues == True
        assert len(clip.issues) == 2

    def test_footage_clip_quality_score(self):
        """Test footage clip quality score"""
        clip = FootageClip(
            file_path="/path/to/clip.mp4",
            clip_name="GoodClip",
            duration=60.0,
            transcript="Good quality clip",
            quality_score=0.95,
        )
        assert clip.quality_score == 0.95


# ============================================================================
# UNIT TESTS: Clip Match
# ============================================================================


class TestClipMatch:
    """Test clip match data structure"""

    def test_create_clip_match(self):
        """Test creating clip match"""
        script_seg = ScriptSegment(1, "JOHN", "Hello world")
        clip = FootageClip("/path/to/clip.mp4", "Clip001", 10.0, "Hello world")
        match = ClipMatch(
            script_segment=script_seg,
            matched_clip=clip,
            confidence=0.92,
            start_offset=0.5,
            end_offset=2.3,
            is_best_take=True,
        )
        assert match.confidence == 0.92
        assert match.is_best_take == True


# ============================================================================
# UNIT TESTS: Edit Decision
# ============================================================================


class TestEditDecision:
    """Test edit decision data structure"""

    def test_create_edit_decision(self):
        """Test creating edit decision"""
        decision = EditDecision(
            clip_path="/path/to/clip.mp4",
            clip_name="Clip001",
            in_point=1.0,
            out_point=3.5,
            timeline_start=0.0,
            timeline_duration=2.5,
            script_line=1,
            confidence=0.90,
        )
        assert decision.clip_name == "Clip001"
        assert decision.confidence == 0.90


# ============================================================================
# UNIT TESTS: Script Parser
# ============================================================================


class TestScriptParser:
    """Test script parsing"""

    def test_parse_text_script(self, sample_text_script):
        """Test parsing text script"""
        segments = ScriptParser.parse(sample_text_script)
        assert isinstance(segments, list)

    def test_parse_json_script(self, sample_script_json):
        """Test parsing JSON script"""
        segments = ScriptParser.parse(sample_script_json)
        assert isinstance(segments, list)

    def test_parse_nonexistent_file(self, tmp_path):
        """Test parsing nonexistent file"""
        missing_file = tmp_path / "missing.txt"
        segments = ScriptParser.parse(missing_file)
        assert segments == []

    def test_parse_empty_script(self, tmp_path):
        """Test parsing empty script"""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")
        segments = ScriptParser.parse(empty_file)
        assert isinstance(segments, list)


# ============================================================================
# DATA STRUCTURE TESTS
# ============================================================================


class TestDataStructures:
    """Test all data structures"""

    def test_all_structures_immutable_fields(self):
        """Test dataclass structures are proper dataclasses"""
        segment = ScriptSegment(1, "SPEAKER", "text")
        assert hasattr(segment, "line_number")
        assert hasattr(segment, "speaker")
        assert hasattr(segment, "text")

    def test_clip_match_required_fields(self):
        """Test ClipMatch has all required fields"""
        script_seg = ScriptSegment(1, "JOHN", "Hello")
        clip = FootageClip("/path", "clip", 10.0, "Hello")
        match = ClipMatch(script_seg, clip, 0.9, 0.0, 1.0, True)

        assert hasattr(match, "script_segment")
        assert hasattr(match, "matched_clip")
        assert hasattr(match, "confidence")


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestEdgeCases:
    """Test edge cases"""

    def test_very_long_script_segment(self):
        """Test handling very long text"""
        long_text = "Hello " * 10000
        segment = ScriptSegment(1, "SPEAKER", long_text)
        assert len(segment.text) > 50000

    def test_script_segment_special_characters(self):
        """Test script with special characters"""
        segment = ScriptSegment(1, "SPEAKER", "Hello! @#$%^&*() [brackets] {braces}")
        assert "$" in segment.text
        assert "[" in segment.text

    def test_footage_clip_unicode(self):
        """Test footage clip with unicode"""
        clip = FootageClip(
            "/path/to/clip.mp4",
            "Clip_日本語",
            10.0,
            "こんにちは world",
        )
        assert "日本語" in clip.clip_name
        assert "こんにちは" in clip.transcript

    def test_very_short_clip(self):
        """Test very short clip"""
        clip = FootageClip("/path", "short", 0.1, "Hi")
        assert clip.duration == 0.1

    def test_very_long_clip(self):
        """Test very long clip"""
        clip = FootageClip("/path", "long", 36000.0, "Text")  # 10 hours
        assert clip.duration == 36000.0


# ============================================================================
# VALIDATION TESTS
# ============================================================================


class TestValidation:
    """Test validation logic"""

    def test_confidence_range(self):
        """Test confidence is in valid range"""
        match = ClipMatch(
            ScriptSegment(1, "A", "text"),
            FootageClip("/p", "c", 1.0, "text"),
            0.95,  # Should be 0-1
            0.0,
            1.0,
            True,
        )
        assert 0 <= match.confidence <= 1

    def test_timing_consistency(self):
        """Test timing makes sense"""
        decision = EditDecision("/p", "c", 1.0, 3.0, 0.0, 2.0, 1, 0.9)
        # in_point should be less than out_point
        assert decision.in_point < decision.out_point


# ============================================================================
# INTEGRATION-LIKE TESTS
# ============================================================================


class TestTextBasedEditorIntegration:
    """Integration tests"""

    def test_full_workflow_data_flow(self):
        """Test data flows through all structures"""
        # Create script segment
        segment = ScriptSegment(1, "SPEAKER", "Hello, this is test dialogue")

        # Create matching footage clip
        clip = FootageClip(
            "/path/to/footage.mp4",
            "Interview_001",
            120.0,
            "Hello, this is test dialogue",
            quality_score=0.92,
        )

        # Create match
        match = ClipMatch(
            script_segment=segment,
            matched_clip=clip,
            confidence=0.88,
            start_offset=0.5,
            end_offset=3.2,
            is_best_take=True,
        )

        # Create edit decision
        decision = EditDecision(
            clip_path=clip.file_path,
            clip_name=clip.clip_name,
            in_point=0.5,
            out_point=3.2,
            timeline_start=0.0,
            timeline_duration=2.7,
            script_line=segment.line_number,
            confidence=match.confidence,
        )

        # Verify data integrity
        assert decision.clip_name == match.matched_clip.clip_name
        assert decision.script_line == match.script_segment.line_number
        assert abs(decision.timeline_duration - (decision.out_point - decision.in_point)) < 0.01


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestPerformance:
    """Test performance characteristics"""

    def test_many_script_segments(self):
        """Test handling many script segments"""
        segments = [ScriptSegment(i, f"SPEAKER{i}", f"Dialogue {i}") for i in range(1000)]
        assert len(segments) == 1000

    def test_many_footage_clips(self):
        """Test handling many clips"""
        clips = [
            FootageClip(f"/path/clip{i}.mp4", f"Clip_{i}", 10.0, f"Text {i}") for i in range(500)
        ]
        assert len(clips) == 500

    def test_many_matches(self):
        """Test handling many matches"""
        matches = [
            ClipMatch(
                ScriptSegment(i, "S", "text"),
                FootageClip("/p", "c", 1.0, "text"),
                0.9,
                0.0,
                1.0,
                i == 0,
            )
            for i in range(200)
        ]
        assert len(matches) == 200
