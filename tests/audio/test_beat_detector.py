"""Tests for audio/beat_detector.py"""
import pytest
import numpy as np
from src.audio.beat_detector import Beat, BeatAnalysis, BeatDetectionError, BeatDetector


class TestBeat:
    """Test Beat dataclass"""
    
    def test_beat_creation(self):
        """Test creating beat"""
        beat = Beat(time=5.0, confidence=0.9, tempo=120.0)
        
        assert beat.time == 5.0
        assert beat.confidence == 0.9
        assert beat.tempo == 120.0


class TestBeatDetector:
    """Test BeatDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        detector = BeatDetector(sample_rate=44100)
        
        assert detector.sample_rate == 44100
    
    def test_detect_beats_empty_audio(self):
        """Test detecting beats in empty audio"""
        detector = BeatDetector()
        
        audio = np.array([])
        
        analysis = detector.detect_beats(audio)
        
        assert isinstance(analysis, BeatAnalysis)
        assert len(analysis.beats) == 0


pytestmark = pytest.mark.unit

