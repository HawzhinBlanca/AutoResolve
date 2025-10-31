"""
Comprehensive tests for TranscriptDirector - Transcript-driven editing
"""

import pytest
from unittest.mock import Mock, patch

from src.director.transcript_director import (
    TranscriptDirector,
    KeyMoment,
    TranscriptMarker,
)


@pytest.fixture
def sample_transcript():
    """Sample transcript data for testing"""
    return {
        "segments": [
            {
                "text": "Hello and welcome to this tutorial?",
                "t0": 0.0,
                "t1": 2.0,
                "confidence": 0.95,
            },
            {
                "text": "Today we're going to learn something important.",
                "t0": 2.5,
                "t1": 5.0,
                "confidence": 0.92,
            },
            {
                "text": "Um, uh, like, you know, sort of, um, basically...",
                "t0": 5.5,
                "t1": 8.0,
                "confidence": 0.88,
            },
            {"text": "[pause]", "t0": 8.5, "t1": 11.0, "confidence": 1.0},
            {
                "text": "The key point here is very crucial.",
                "t0": 11.5,
                "t1": 14.0,
                "confidence": 0.96,
            },
        ]
    }


@pytest.fixture
def director():
    """Create TranscriptDirector instance"""
    return TranscriptDirector()


class TestTranscriptDirector:
    """Test suite for TranscriptDirector class"""

    def test_init(self, director):
        """Test initialization"""
        assert director.config is not None
        assert hasattr(director.config, "emphasis_keywords")
        assert hasattr(director.config, "filler_words")

    def test_find_key_moments_questions(self, director, sample_transcript):
        """Test detection of questions"""
        moments = director.find_key_moments(sample_transcript)

        # Should find the question
        question_moments = [m for m in moments if m.type == "question"]
        assert len(question_moments) >= 1
        assert any("?" in m.text for m in question_moments)

    def test_find_key_moments_emphasis(self, director, sample_transcript):
        """Test detection of emphasis keywords"""
        moments = director.find_key_moments(sample_transcript)

        # Should find emphasis words (important, key, crucial)
        emphasis_moments = [m for m in moments if m.type == "emphasis"]
        assert len(emphasis_moments) >= 1

    def test_find_key_moments_filler(self, director, sample_transcript):
        """Test detection of filler words"""
        moments = director.find_key_moments(sample_transcript)

        # Should find segment with many filler words
        filler_moments = [m for m in moments if m.type == "filler"]
        assert len(filler_moments) >= 1

    def test_find_key_moments_pause(self, director, sample_transcript):
        """Test detection of pauses"""
        moments = director.find_key_moments(sample_transcript)

        # Should find the pause
        pause_moments = [m for m in moments if m.type == "pause"]
        assert len(pause_moments) >= 1

    def test_find_key_moments_sorted_by_importance(self, director, sample_transcript):
        """Test that moments are sorted by importance"""
        moments = director.find_key_moments(sample_transcript)

        # Check sorting
        for i in range(len(moments) - 1):
            assert moments[i].importance >= moments[i + 1].importance

    def test_find_key_moments_invalid_transcript(self, director):
        """Test with invalid transcript"""
        result = director.find_key_moments(None)
        assert result == []

        result = director.find_key_moments({})
        assert result == []

        result = director.find_key_moments({"segments": []})
        assert result == []

    def test_find_key_moments_low_confidence(self, director):
        """Test filtering of low confidence segments"""
        transcript = {
            "segments": [
                {"text": "Test", "t0": 0.0, "t1": 1.0, "confidence": 0.3},
                {"text": "Test 2", "t0": 1.0, "t1": 2.0, "confidence": 0.95},
            ]
        }

        moments = director.find_key_moments(transcript)

        # Low confidence segment should be filtered out
        assert all(m.confidence >= director.config.min_confidence for m in moments)

    def test_generate_markers(self, director, sample_transcript):
        """Test marker generation"""
        markers = director.generate_markers(sample_transcript)

        assert len(markers) > 0
        assert all(isinstance(m, TranscriptMarker) for m in markers)

        # Check marker properties
        for marker in markers:
            assert marker.time >= 0.0
            assert marker.name
            assert marker.color in ["Blue", "Green", "Yellow", "Red"]

    def test_generate_markers_color_coding(self, director):
        """Test marker color coding"""
        transcript = {
            "segments": [
                {"text": "This is a question?", "t0": 0.0, "t1": 1.0},
                {"text": "This is important.", "t0": 1.0, "t1": 2.0},
                {"text": "Um, uh, like, you know.", "t0": 2.0, "t1": 3.0},
                {"text": "Regular statement.", "t0": 3.0, "t1": 4.0},
            ]
        }

        markers = director.generate_markers(transcript)

        # Check color coding
        question_markers = [m for m in markers if "?" in m.name]
        if question_markers:
            assert all(m.color == "Green" for m in question_markers)

    def test_generate_markers_invalid_transcript(self, director):
        """Test marker generation with invalid transcript"""
        result = director.generate_markers(None)
        assert result == []

        result = director.generate_markers({})
        assert result == []

    def test_suggest_cuts(self, director, sample_transcript):
        """Test cut suggestions"""
        cuts = director.suggest_cuts(sample_transcript)

        assert isinstance(cuts, list)
        if cuts:
            # Check cut structure
            for cut in cuts:
                assert "time" in cut
                assert "type" in cut
                assert "reason" in cut
                assert "confidence" in cut
                assert "text_preview" in cut

                # All suggested cuts should be low importance
                assert cut["confidence"] < 0.3

    def test_analyze_engagement(self, director, sample_transcript):
        """Test engagement analysis"""
        analysis = director.analyze_engagement(sample_transcript)

        assert "score" in analysis
        assert "high_value_moments" in analysis
        assert "low_value_moments" in analysis
        assert "questions" in analysis
        assert "filler_segments" in analysis
        assert "insights" in analysis

        # Check score range
        assert 0.0 <= analysis["score"] <= 1.0

        # Check counts
        assert analysis["high_value_moments"] >= 0
        assert analysis["low_value_moments"] >= 0
        assert analysis["questions"] >= 0
        assert analysis["filler_segments"] >= 0

        # Check insights is a list
        assert isinstance(analysis["insights"], list)

    def test_analyze_engagement_empty_transcript(self, director):
        """Test engagement analysis with empty transcript"""
        transcript = {"segments": []}

        analysis = director.analyze_engagement(transcript)

        assert analysis["score"] == 0.0
        assert analysis["insights"] == []

    def test_analyze_engagement_high_filler(self, director):
        """Test engagement analysis with high filler content"""
        transcript = {
            "segments": [
                {
                    "text": "um, uh, like, you know",
                    "t0": i * 2.0,
                    "t1": (i + 1) * 2.0,
                    "confidence": 0.9,
                }
                for i in range(10)
            ]
        }

        analysis = director.analyze_engagement(transcript)

        # Should detect high filler usage
        filler_insights = [i for i in analysis["insights"] if "filler" in i.lower()]
        assert len(filler_insights) > 0


class TestKeyMoment:
    """Test suite for KeyMoment dataclass"""

    def test_create_key_moment(self):
        """Test creating KeyMoment"""
        moment = KeyMoment(
            time=10.5,
            type="question",
            importance=0.9,
            text="What is this?",
            confidence=0.95,
        )

        assert moment.time == 10.5
        assert moment.type == "question"
        assert moment.importance == 0.9
        assert moment.text == "What is this?"
        assert moment.confidence == 0.95

    def test_key_moment_types(self):
        """Test different moment types"""
        types = ["question", "emphasis", "filler", "pause"]

        for moment_type in types:
            moment = KeyMoment(
                time=0.0, type=moment_type, importance=0.5, text="test"
            )
            assert moment.type == moment_type


class TestTranscriptMarker:
    """Test suite for TranscriptMarker dataclass"""

    def test_create_marker(self):
        """Test creating TranscriptMarker"""
        marker = TranscriptMarker(
            time=10.5, name="Test Marker", color="Blue", note="Test note"
        )

        assert marker.time == 10.5
        assert marker.name == "Test Marker"
        assert marker.color == "Blue"
        assert marker.note == "Test note"

    def test_marker_default_values(self):
        """Test marker default values"""
        marker = TranscriptMarker(time=10.5, name="Test")

        assert marker.color == "Blue"  # Default color
        assert marker.note == ""  # Default note


class TestIntegration:
    """Integration tests for TranscriptDirector"""

    def test_full_workflow(self, director):
        """Test complete workflow from transcript to cuts"""
        transcript = {
            "segments": [
                {
                    "text": "Welcome to this tutorial?",
                    "t0": 0.0,
                    "t1": 2.0,
                    "confidence": 0.95,
                },
                {
                    "text": "Today's key point is important.",
                    "t0": 2.5,
                    "t1": 5.0,
                    "confidence": 0.92,
                },
                {
                    "text": "Um, uh, like, you know, um, uh, basically...",
                    "t0": 5.5,
                    "t1": 8.0,
                    "confidence": 0.88,
                },
                {
                    "text": "Let's remember this crucial detail.",
                    "t0": 8.5,
                    "t1": 11.0,
                    "confidence": 0.96,
                },
            ]
        }

        # Find key moments
        moments = director.find_key_moments(transcript)
        assert len(moments) > 0

        # Generate markers
        markers = director.generate_markers(transcript)
        assert len(markers) > 0

        # Suggest cuts
        cuts = director.suggest_cuts(transcript)
        # May or may not have cuts depending on content

        # Analyze engagement
        analysis = director.analyze_engagement(transcript)
        assert 0.0 <= analysis["score"] <= 1.0

    def test_performance_large_transcript(self, director):
        """Test performance with large transcript"""
        # Create large transcript
        transcript = {
            "segments": [
                {
                    "text": f"Segment {i} with some content.",
                    "t0": i * 2.0,
                    "t1": (i + 1) * 2.0,
                    "confidence": 0.9,
                }
                for i in range(1000)
            ]
        }

        # Should handle large transcripts efficiently
        moments = director.find_key_moments(transcript)
        assert isinstance(moments, list)

        markers = director.generate_markers(transcript)
        assert isinstance(markers, list)
