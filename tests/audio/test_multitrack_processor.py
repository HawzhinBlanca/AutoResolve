"""Tests for audio/multitrack_processor.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.audio.multitrack_processor import (
    AudioTrackType, AudioEffect, AudioTrack, MixBus, MultiTrackAudioProcessor
)


class TestAudioTrackType:
    """Test AudioTrackType enum"""
    
    def test_track_type_values(self):
        """Test track type values"""
        assert AudioTrackType.DIALOGUE.value == "dialogue"
        assert AudioTrackType.MUSIC.value == "music"
        assert AudioTrackType.SFX.value == "sfx"


class TestAudioTrack:
    """Test AudioTrack"""
    
    def test_track_creation(self):
        """Test creating audio track"""
        track = AudioTrack(
            track_id="track_1",
            name="Dialogue Track",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000)
        )
        
        assert track.track_id == "track_1"
        assert track.track_type == AudioTrackType.DIALOGUE


class TestMixBus:
    """Test MixBus"""
    
    def test_bus_creation(self):
        """Test creating mix bus"""
        bus = MixBus(name="Master", bus_type="master")
        
        assert bus.name == "Master"
        assert bus.bus_type == "master"


class TestMultiTrackAudioProcessor:
    """Test MultiTrackAudioProcessor"""
    
    def test_processor_initialization(self):
        """Test processor initialization"""
        processor = MultiTrackAudioProcessor(sample_rate=48000)
        
        assert processor.sample_rate == 48000
    
    def test_add_track(self):
        """Test adding track"""
        processor = MultiTrackAudioProcessor()
        
        track = AudioTrack(
            track_id="track_1",
            name="Test",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000)
        )
        
        processor.add_track(track)
        
        assert processor.get_track("track_1") is track
    
    def test_process_tracks(self):
        """Test processing tracks"""
        processor = MultiTrackAudioProcessor()
        
        track = AudioTrack(
            track_id="track_1",
            name="Test",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000)
        )
        
        processor.add_track(track)
        
        result = processor.process_tracks()
        
        assert isinstance(result, np.ndarray) or isinstance(result, dict)


pytestmark = pytest.mark.unit

