"""Tests for audio/auto_ducking.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.audio.auto_ducking import (
    DuckingMode, DetectionMethod, DuckingProfile, DuckingRegion,
    AudioAnalyzer, AutoDuckingSystem, db_to_linear, linear_to_db
)


class TestDuckingEnums:
    """Test ducking enums"""
    
    def test_ducking_mode(self):
        """Test DuckingMode enum"""
        assert DuckingMode.DIALOGUE.value == "dialogue"
        assert DuckingMode.VOICEOVER.value == "voiceover"
    
    def test_detection_method(self):
        """Test DetectionMethod enum"""
        assert DetectionMethod.ENERGY.value == "energy"
        assert DetectionMethod.VOICE_ACTIVITY.value == "vad"


class TestDuckingProfile:
    """Test DuckingProfile"""
    
    def test_profile_creation(self):
        """Test creating profile"""
        profile = DuckingProfile(
            threshold_db=-20.0,
            ratio=4.0,
            duck_amount_db=-12.0
        )
        
        assert profile.threshold_db == -20.0
        assert profile.ratio == 4.0
        assert profile.duck_amount_db == -12.0


class TestAudioAnalyzer:
    """Test AudioAnalyzer"""
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization"""
        analyzer = AudioAnalyzer(sample_rate=48000)
        
        assert analyzer.sample_rate == 48000
    
    def test_detect_speech_energy(self):
        """Test energy-based speech detection"""
        analyzer = AudioAnalyzer(sample_rate=48000)
        
        # Create audio with high energy (speech-like)
        audio = np.random.randn(48000).astype(np.float32) * 0.5
        
        regions = analyzer.detect_speech(audio, DetectionMethod.ENERGY)
        
        assert isinstance(regions, np.ndarray)


class TestDbConversions:
    """Test dB conversion functions"""
    
    def test_db_to_linear(self):
        """Test dB to linear conversion"""
        assert db_to_linear(0.0) == pytest.approx(1.0)
        assert db_to_linear(-6.0) == pytest.approx(0.5, abs=0.1)
    
    def test_linear_to_db(self):
        """Test linear to dB conversion"""
        assert linear_to_db(1.0) == pytest.approx(0.0)
        assert linear_to_db(0.5) == pytest.approx(-6.0, abs=0.5)


pytestmark = pytest.mark.unit

