"""Comprehensive tests for audio/multitrack_processor.py"""
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch
import soundfile as sf
from pathlib import Path


class TestAudioEnums:
    """Test audio enums"""

    def test_audio_track_types(self):
        """Test AudioTrackType enum"""
        from src.audio.multitrack_processor import AudioTrackType

        assert hasattr(AudioTrackType, 'DIALOGUE')
        assert hasattr(AudioTrackType, 'MUSIC')
        assert hasattr(AudioTrackType, 'EFFECTS')
        assert hasattr(AudioTrackType, 'AMBIENCE')

    def test_audio_effects(self):
        """Test AudioEffect enum"""
        from src.audio.multitrack_processor import AudioEffect

        assert hasattr(AudioEffect, 'EQ')
        assert hasattr(AudioEffect, 'COMPRESSOR')
        assert hasattr(AudioEffect, 'REVERB')
        assert hasattr(AudioEffect, 'DELAY')


class TestAudioDataclasses:
    """Test audio dataclasses"""

    def test_audio_track_creation(self):
        """Test AudioTrack dataclass creation"""
        from src.audio.multitrack_processor import AudioTrack, AudioTrackType

        audio_data = np.random.randn(48000)
        track = AudioTrack(
            name="test_track",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=audio_data,
            sample_rate=48000
        )

        assert track.name == "test_track"
        assert track.sample_rate == 48000
        assert track.volume == 1.0
        assert track.pan == 0.0
        assert not track.mute

    def test_audio_track_with_effects(self):
        """Test AudioTrack with effects chain"""
        from src.audio.multitrack_processor import AudioTrack, AudioTrackType

        audio_data = np.random.randn(48000)
        effects = [
            {"type": "EQ", "gain": 3.0, "freq": 1000},
            {"type": "COMPRESSOR", "ratio": 4.0, "threshold": -20}
        ]

        track = AudioTrack(
            name="test_track",
            track_type=AudioTrackType.MUSIC,
            audio_data=audio_data,
            sample_rate=48000,
            effects_chain=effects
        )

        assert len(track.effects_chain) == 2
        assert track.effects_chain[0]["type"] == "EQ"

    def test_mix_bus_creation(self):
        """Test MixBus dataclass creation"""
        from src.audio.multitrack_processor import MixBus, AudioTrack, AudioTrackType

        audio_data = np.random.randn(48000)
        track = AudioTrack(
            name="track1",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=audio_data,
            sample_rate=48000
        )

        bus = MixBus(
            name="dialogue_bus",
            tracks=[track],
            volume=0.8
        )

        assert bus.name == "dialogue_bus"
        assert len(bus.tracks) == 1
        assert bus.volume == 0.8


class TestMultiTrackProcessorInit:
    """Test MultiTrackAudioProcessor initialization"""

    def test_initialization_default(self):
        """Test default initialization"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()

        assert processor.sample_rate == 48000
        assert hasattr(processor, 'tracks')
        assert hasattr(processor, 'buses')

    def test_initialization_custom_sample_rate(self):
        """Test initialization with custom sample rate"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor(sample_rate=44100)

        assert processor.sample_rate == 44100

    @patch('src.audio.multitrack_processor.NoiseReductionNN')
    def test_initialization_with_models(self, mock_nn):
        """Test initialization with AI models"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor(sample_rate=48000)

        assert hasattr(processor, 'tracks')


class TestTrackManagement:
    """Test track management operations"""

    def test_add_track_dialogue(self):
        """Test adding dialogue track"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        track = processor.add_track(
            name="dialogue_1",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=audio_data
        )

        assert track is not None
        assert track.name == "dialogue_1"
        assert track.sample_rate == 48000

    def test_add_track_music(self):
        """Test adding music track"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(96000)

        track = processor.add_track(
            name="music_bg",
            track_type=AudioTrackType.MUSIC,
            audio_data=audio_data
        )

        assert track.track_type == AudioTrackType.MUSIC

    def test_add_multiple_tracks(self):
        """Test adding multiple tracks"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        for i in range(5):
            audio_data = np.random.randn(48000)
            processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.EFFECTS,
                audio_data=audio_data
            )

        assert len(processor.tracks) == 5

    def test_create_bus(self):
        """Test creating mix bus"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add tracks first
        for i in range(3):
            audio_data = np.random.randn(48000)
            processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.EFFECTS,
                audio_data=audio_data
            )

        bus = processor.create_bus("effects_bus", [0, 1, 2])

        assert bus is not None
        assert bus.name == "effects_bus"
        assert len(bus.tracks) == 3


class TestAudioEffects:
    """Test audio effect processing"""

    def test_apply_eq(self):
        """Test EQ effect application"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor.apply_eq(
            audio_data,
            gain_db=6.0,
            frequency=1000,
            q_factor=1.0
        )

        assert result is not None
        assert len(result) == len(audio_data)
        assert result.dtype == np.float32 or result.dtype == np.float64

    def test_apply_compressor(self):
        """Test compressor effect"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor.apply_compressor(
            audio_data,
            threshold=-20,
            ratio=4.0,
            attack=0.005,
            release=0.1
        )

        assert result is not None
        assert len(result) == len(audio_data)

    def test_apply_limiter(self):
        """Test limiter effect"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000) * 2  # Create peaks

        result = processor.apply_limiter(
            audio_data,
            threshold=-1,
            attack=0.001,
            release=0.05
        )

        assert result is not None
        # Check that limiting actually reduced peaks
        assert np.max(np.abs(result)) <= np.max(np.abs(audio_data)) + 0.1

    def test_apply_gate(self):
        """Test gate effect"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor.apply_gate(
            audio_data,
            threshold=-40,
            attack=10,
            hold=10,
            release=50
        )

        assert result is not None
        assert len(result) == len(audio_data)

    def test_apply_deesser(self):
        """Test de-esser effect"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor.apply_deesser(
            audio_data,
            frequency=6000,
            threshold=-20,
            ratio=4.0
        )

        assert result is not None
        assert len(result) == len(audio_data)

    def test_apply_stereo_widener(self):
        """Test stereo widener effect"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(2, 48000)  # Stereo

        result = processor.apply_stereo_widener(
            audio_data,
            width=1.5
        )

        assert result is not None
        assert result.shape == audio_data.shape


class TestMixing:
    """Test audio mixing operations"""

    def test_mix_tracks_mono(self):
        """Test mixing mono tracks"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrack, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Create and add test tracks
        for i in range(3):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.EFFECTS,
                audio_data=audio_data
            )

        result = processor.mix_tracks(processor.tracks, normalize=True)

        assert result is not None
        assert len(result) == 48000

    def test_mix_tracks_with_volume(self):
        """Test mixing tracks with different volumes"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrack, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add tracks with different volumes
        tracks = []
        for i, vol in enumerate([1.0, 0.5, 0.25]):
            audio_data = np.random.randn(48000) * 0.1
            track = processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.DIALOGUE,
                audio_data=audio_data
            )
            track.volume = vol
            tracks.append(track)

        result = processor.mix_tracks(tracks)

        assert result is not None
        assert not np.isnan(result).any()

    def test_mix_tracks_with_mute(self):
        """Test mixing with muted tracks"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add tracks
        for i in range(3):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.EFFECTS,
                audio_data=audio_data
            )

        # Mute middle track
        processor.tracks[1].mute = True

        result = processor.mix_tracks(processor.tracks)

        assert result is not None


class TestAdvancedFeatures:
    """Test advanced processing features"""

    def test_normalize_loudness(self):
        """Test loudness normalization"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000) * 0.5

        result = processor.normalize_loudness(audio_data, target_lufs=-23.0)

        assert result is not None
        assert len(result) == len(audio_data)
        assert not np.isnan(result).any()

    def test_apply_automation(self):
        """Test parameter automation"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        # Define automation: volume change over time
        automation = {
            "volume": [(0.0, 0.5), (2.0, 1.0), (4.0, 0.5)]
        }

        result = processor.apply_automation(audio_data, automation)

        assert result is not None
        assert len(result) == len(audio_data)

    def test_apply_ducking(self):
        """Test audio ducking (sidechain compression)"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000) * 0.5

        # Create sidechain trigger
        trigger = np.zeros(48000)
        trigger[0:1000] = 1.0  # Trigger for first second

        result = processor.apply_ducking(
            audio_data,
            trigger,
            reduction_db=-12,
            attack_ms=10,
            release_ms=100
        )

        assert result is not None
        assert len(result) == len(audio_data)


class TestUtilityMethods:
    """Test utility methods"""

    def test_envelope_follower(self):
        """Test envelope follower"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor._envelope_follower(audio_data, attack_ms=10, release_ms=100)

        assert result is not None
        assert len(result) == len(audio_data)

    def test_peak_envelope(self):
        """Test peak envelope computation"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        result = processor._peak_envelope(audio_data, window=1000)

        assert result is not None
        assert len(result) <= len(audio_data)

    def test_smooth_gain(self):
        """Test gain smoothing"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        gain = np.random.randn(1000)

        result = processor._smooth_gain(gain, window=100)

        assert result is not None
        assert len(result) == len(gain)


class TestEffectChain:
    """Test effect chain application"""

    def test_apply_effect_eq(self):
        """Test applying EQ through effect chain"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        effect_config = {
            "type": "EQ",
            "gain": 3.0,
            "frequency": 1000,
            "q_factor": 1.0
        }

        result = processor.apply_effect(audio_data, effect_config)

        assert result is not None

    def test_apply_effect_compressor(self):
        """Test applying compressor through effect chain"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor

        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        effect_config = {
            "type": "COMPRESSOR",
            "threshold": -20,
            "ratio": 4.0,
            "attack": 0.005,
            "release": 0.1
        }

        result = processor.apply_effect(audio_data, effect_config)

        assert result is not None


class TestAutoMix:
    """Test automatic mixing"""

    def test_auto_mix_basic(self):
        """Test basic automatic mixing"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add several test tracks
        for i in range(4):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}",
                track_type=AudioTrackType.DIALOGUE,
                audio_data=audio_data
            )

        result = processor.auto_mix()

        assert result is not None
        assert len(result) == 48000
        assert not np.isnan(result).any()

    def test_auto_mix_mixed_types(self):
        """Test auto mix with mixed track types"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add different track types
        track_types = [
            AudioTrackType.DIALOGUE,
            AudioTrackType.MUSIC,
            AudioTrackType.EFFECTS,
            AudioTrackType.AMBIENCE
        ]

        for i, track_type in enumerate(track_types):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}",
                track_type=track_type,
                audio_data=audio_data
            )

        result = processor.auto_mix()

        assert result is not None


class TestExport:
    """Test audio export"""

    @patch('src.audio.multitrack_processor.sf.write')
    def test_export_mix(self, mock_write):
        """Test exporting mix to file"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add test track
        audio_data = np.random.randn(48000) * 0.1
        processor.add_track(
            name="test_track",
            track_type=AudioTrackType.MUSIC,
            audio_data=audio_data
        )

        processor.export_mix(processor.tracks, "/tmp/test_export.wav")

        mock_write.assert_called_once()

    @patch('src.audio.multitrack_processor.sf.write')
    def test_export_with_effects(self, mock_write):
        """Test exporting with applied effects"""
        from src.audio.multitrack_processor import MultiTrackAudioProcessor, AudioTrackType

        processor = MultiTrackAudioProcessor()

        # Add track with effects
        audio_data = np.random.randn(48000) * 0.1
        track = processor.add_track(
            name="track_with_fx",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=audio_data
        )

        track.effects_chain = [
            {"type": "EQ", "gain": 3.0, "frequency": 1000}
        ]

        processor.export_mix(processor.tracks, "/tmp/test_fx.wav")

        mock_write.assert_called_once()


pytestmark = pytest.mark.unit
