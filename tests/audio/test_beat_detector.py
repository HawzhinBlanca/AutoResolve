"""Tests for audio/beat_detector.py"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.audio.beat_detector import Beat, BeatAnalysis, BeatDetectionError, BeatDetector


class TestBeat:
    """Test Beat dataclass"""

    def test_beat_creation(self):
        """Test creating beat"""
        beat = Beat(time=5.0, strength=0.9, tempo=120.0, bar_position=1)

        assert beat.time == 5.0
        assert beat.strength == 0.9
        assert beat.tempo == 120.0
        assert beat.bar_position == 1

    def test_beat_minimal(self):
        """Test beat with minimal fields"""
        beat = Beat(time=1.0, strength=0.5)

        assert beat.time == 1.0
        assert beat.strength == 0.5
        assert beat.tempo is None
        assert beat.bar_position is None


class TestBeatAnalysis:
    """Test BeatAnalysis dataclass"""

    def test_beat_analysis_creation(self):
        """Test creating beat analysis"""
        beats = [Beat(time=1.0, strength=0.8), Beat(time=2.0, strength=0.9)]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.95, total_beats=2, duration=5.0
        )

        assert len(analysis.beats) == 2
        assert analysis.tempo == 120.0
        assert analysis.tempo_confidence == 0.95
        assert analysis.total_beats == 2
        assert analysis.duration == 5.0


class TestBeatDetector:
    """Test BeatDetector"""

    def test_detector_initialization(self):
        """Test detector initialization with default config"""
        detector = BeatDetector()

        assert detector.is_available()
        assert detector.librosa is not None

    def test_detector_available(self):
        """Test checking if detector is available"""
        detector = BeatDetector()
        assert detector.is_available()

    def test_detector_repr(self):
        """Test detector string representation"""
        detector = BeatDetector()
        repr_str = repr(detector)
        assert "BeatDetector" in repr_str

    def test_detect_beats_file_not_found(self):
        """Test detecting beats with non-existent file"""
        detector = BeatDetector()

        with pytest.raises(BeatDetectionError, match="Audio file not found"):
            detector.detect_beats("/nonexistent/file.mp3")

    @patch("src.audio.beat_detector.BeatDetector.detect_beats")
    def test_snap_cuts_to_beats(self, mock_detect):
        """Test snapping cuts to beats"""
        detector = BeatDetector()

        beats = [
            Beat(time=1.0, strength=0.8),
            Beat(time=2.0, strength=0.9),
            Beat(time=3.0, strength=0.85),
        ]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.95, total_beats=3, duration=5.0
        )

        cut_times = [1.05, 2.1, 3.5]
        snapped = detector.snap_cuts_to_beats(cut_times, analysis)

        assert len(snapped) == 3
        # Check that snaps are tuples of (original, snapped)
        for original, snapped_time in snapped:
            assert isinstance(original, float)
            assert isinstance(snapped_time, float)

    def test_snap_cuts_empty_beats(self):
        """Test snapping cuts when no beats available"""
        detector = BeatDetector()
        analysis = BeatAnalysis(
            beats=[], tempo=120.0, tempo_confidence=0.95, total_beats=0, duration=5.0
        )

        cut_times = [1.0, 2.0]
        snapped = detector.snap_cuts_to_beats(cut_times, analysis)

        assert len(snapped) == 2
        # Should return original times unchanged
        for original, snapped_time in snapped:
            assert original == snapped_time

    def test_get_beat_markers(self):
        """Test generating beat markers"""
        detector = BeatDetector()

        beats = [Beat(time=float(i), strength=0.8, bar_position=(i % 4) + 1) for i in range(8)]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.95, total_beats=8, duration=8.0
        )

        markers = detector.get_beat_markers(analysis, every_n_beats=4)

        assert len(markers) == 2
        assert all("time" in m and "name" in m and "color" in m for m in markers)
        assert "Bar 1" in markers[0]["name"]

    def test_get_beat_markers_empty(self):
        """Test generating markers with no beats"""
        detector = BeatDetector()
        analysis = BeatAnalysis(
            beats=[], tempo=120.0, tempo_confidence=0.95, total_beats=0, duration=0
        )

        markers = detector.get_beat_markers(analysis)

        assert len(markers) == 0

    def test_suggest_cut_points(self):
        """Test suggesting cut points"""
        detector = BeatDetector()

        beats = [
            Beat(time=float(i), strength=0.8 + 0.1 * (i % 2), bar_position=(i % 4) + 1)
            for i in range(16)
        ]
        analysis = BeatAnalysis(
            beats=beats, tempo=120.0, tempo_confidence=0.95, total_beats=16, duration=16.0
        )

        cut_points = detector.suggest_cut_points(
            analysis, segment_length=4.0, prefer_downbeats=True
        )

        assert len(cut_points) > 0
        assert all(isinstance(p, float) for p in cut_points)

    def test_suggest_cut_points_empty(self):
        """Test suggesting cut points with no beats"""
        detector = BeatDetector()
        analysis = BeatAnalysis(
            beats=[], tempo=120.0, tempo_confidence=0.95, total_beats=0, duration=10.0
        )

        cut_points = detector.suggest_cut_points(analysis)

        assert len(cut_points) == 0


pytestmark = pytest.mark.unit
