"""
Comprehensive tests for audio/multitrack_processor.py
Merged from test_multitrack_processor.py, _comprehensive.py, and _robust.py
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from src.audio.multitrack_processor import (
    AudioEffect,
    AudioTrack,
    AudioTrackType,
    MixBus,
    MultiTrackAudioProcessor,
)


@pytest.fixture
def mock_processor_init():
    """Fixture to properly mock MultiTrackAudioProcessor initialization"""
    with (
        patch("src.audio.multitrack_processor.torch.device") as mock_device,
        patch("src.audio.multitrack_processor.torch.cuda.is_available", return_value=False),
        patch("src.audio.multitrack_processor.torch.backends.mps.is_available", return_value=False),
        patch("src.audio.multitrack_processor.NoiseReductionNN") as mock_nn,
        patch("src.audio.multitrack_processor.pyln.Meter") as mock_meter,
    ):
        mock_device_instance = MagicMock()
        mock_device.return_value = mock_device_instance
        mock_nn_instance = MagicMock()
        mock_nn_instance.to.return_value = mock_nn_instance
        mock_nn_instance.eval.return_value = None
        mock_nn.return_value = mock_nn_instance
        mock_meter_instance = MagicMock()
        mock_meter.return_value = mock_meter_instance
        yield


# ============================================================================
# ENUM TESTS
# ============================================================================


class TestAudioTrackType:
    """Test AudioTrackType enum"""

    def test_track_type_values(self):
        """Test track type values"""
        assert AudioTrackType.DIALOGUE.value == "dialogue"
        assert AudioTrackType.MUSIC.value == "music"
        assert AudioTrackType.EFFECTS.value == "effects"
        assert AudioTrackType.AMBIENCE.value == "ambience"
        assert AudioTrackType.VOICEOVER.value == "voiceover"
        assert AudioTrackType.FOLEY.value == "foley"

    def test_track_type_has_attributes(self):
        """Test track type has all expected attributes"""
        assert hasattr(AudioTrackType, "DIALOGUE")
        assert hasattr(AudioTrackType, "MUSIC")
        assert hasattr(AudioTrackType, "EFFECTS")
        assert hasattr(AudioTrackType, "AMBIENCE")


class TestAudioEffect:
    """Test AudioEffect enum"""

    def test_effect_values(self):
        """Test effect enum values"""
        assert AudioEffect.EQ.value == "equalizer"
        assert AudioEffect.COMPRESSOR.value == "compressor"
        assert AudioEffect.REVERB.value == "reverb"
        assert AudioEffect.DELAY.value == "delay"
        assert AudioEffect.CHORUS.value == "chorus"

    def test_effect_has_attributes(self):
        """Test effect has all expected attributes"""
        assert hasattr(AudioEffect, "EQ")
        assert hasattr(AudioEffect, "COMPRESSOR")
        assert hasattr(AudioEffect, "REVERB")
        assert hasattr(AudioEffect, "DELAY")


# ============================================================================
# DATACLASS TESTS
# ============================================================================


class TestAudioTrack:
    """Test AudioTrack dataclass"""

    def test_track_creation(self):
        """Test creating audio track"""
        track = AudioTrack(
            name="Dialogue Track",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )

        assert track.name == "Dialogue Track"
        assert track.track_type == AudioTrackType.DIALOGUE
        assert track.sample_rate == 48000
        assert track.volume == 1.0
        assert track.pan == 0.0
        assert not track.mute
        assert not track.solo

    def test_track_custom_values(self):
        """Test AudioTrack with custom values"""
        track = AudioTrack(
            name="loud_dialogue",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.random.randn(48000),
            sample_rate=44100,
            volume=2.0,
            pan=-0.5,
            mute=True,
            solo=True,
        )

        assert track.volume == 2.0
        assert track.pan == -0.5
        assert track.mute is True
        assert track.solo is True

    def test_track_with_effects(self):
        """Test AudioTrack with effects chain"""
        effects = [
            {"type": "EQ", "gain": 3.0, "freq": 1000},
            {"type": "COMPRESSOR", "ratio": 4.0, "threshold": -20},
        ]

        track = AudioTrack(
            name="test_track",
            track_type=AudioTrackType.MUSIC,
            audio_data=np.random.randn(48000),
            sample_rate=48000,
            effects_chain=effects,
        )

        assert len(track.effects_chain) == 2
        assert track.effects_chain[0]["type"] == "EQ"


class TestMixBus:
    """Test MixBus dataclass"""

    def test_bus_creation(self):
        """Test creating mix bus"""
        track = AudioTrack(
            name="Test Track",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )
        bus = MixBus(name="Master", tracks=[track])

        assert bus.name == "Master"
        assert len(bus.tracks) == 1

    def test_bus_with_volume(self):
        """Test MixBus with custom volume"""
        track = AudioTrack(
            name="track1",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.random.randn(48000),
            sample_rate=48000,
        )

        bus = MixBus(name="dialogue_bus", tracks=[track], volume=0.8, send_level=0.5)

        assert bus.name == "dialogue_bus"
        assert len(bus.tracks) == 1
        assert bus.volume == 0.8
        assert bus.send_level == 0.5


# ============================================================================
# PROCESSOR INITIALIZATION TESTS
# ============================================================================


class TestMultiTrackProcessorInit:
    """Test MultiTrackAudioProcessor initialization"""

    def test_initialization_default(self, mock_processor_init):
        """Test default initialization"""
        processor = MultiTrackAudioProcessor(sample_rate=48000)
        assert processor.sample_rate == 48000
        assert processor.target_loudness == -23.0
        assert hasattr(processor, "tracks")
        assert hasattr(processor, "buses")
        assert isinstance(processor.tracks, list)
        assert len(processor.tracks) == 0

    def test_initialization_custom_sample_rate(self, mock_processor_init):
        """Test initialization with custom sample rate"""
        processor = MultiTrackAudioProcessor(sample_rate=44100)
        assert processor.sample_rate == 44100

    def test_initialization_large_sample_rate(self, mock_processor_init):
        """Test processor with large sample rate"""
        processor = MultiTrackAudioProcessor(sample_rate=192000)
        assert processor.sample_rate == 192000


# ============================================================================
# TRACK MANAGEMENT TESTS
# ============================================================================


class TestTrackManagement:
    """Test track management operations"""

    def test_add_track_dialogue(self, mock_processor_init):
        """Test adding dialogue track"""
        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000)

        track = processor.add_track(
            name="dialogue_1", track_type=AudioTrackType.DIALOGUE, audio_data=audio_data
        )

        assert track is not None
        assert track.name == "dialogue_1"
        assert track.track_type == AudioTrackType.DIALOGUE
        assert track.sample_rate == 48000

    def test_add_track_music(self, mock_processor_init):
        """Test adding music track"""
        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(96000)

        track = processor.add_track(
            name="music_bg", track_type=AudioTrackType.MUSIC, audio_data=audio_data
        )

        assert track.track_type == AudioTrackType.MUSIC

    def test_add_multiple_tracks(self, mock_processor_init):
        """Test adding multiple tracks"""
        processor = MultiTrackAudioProcessor()

        for i in range(5):
            audio_data = np.random.randn(48000)
            processor.add_track(
                name=f"track_{i}", track_type=AudioTrackType.EFFECTS, audio_data=audio_data
            )

        assert len(processor.tracks) == 5

    def test_add_track_from_file(self, mock_processor_init, tmp_path):
        """Test adding track from file"""
        with patch("librosa.load") as mock_load:
            mock_load.return_value = (np.zeros(48000), 48000)
            processor = MultiTrackAudioProcessor()
            audio_file = tmp_path / "test.wav"
            audio_file.write_bytes(b"fake")
            track = processor.add_track(str(audio_file), "Test", AudioTrackType.DIALOGUE)
            assert track.name == "Test"
            assert track.track_type == AudioTrackType.DIALOGUE

    def test_create_bus(self, mock_processor_init):
        """Test creating mix bus"""
        processor = MultiTrackAudioProcessor()
        track1 = AudioTrack(
            name="Track 1",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )
        track2 = AudioTrack(
            name="Track 2",
            track_type=AudioTrackType.MUSIC,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )
        processor.tracks = [track1, track2]
        bus = processor.create_bus("Test Bus", [0, 1])
        assert bus.name == "Test Bus"
        assert len(bus.tracks) == 2


# ============================================================================
# AUDIO EFFECT TESTS
# ============================================================================


class TestAudioEffects:
    """Test audio effect processing"""

    def test_apply_eq_single_band(self, mock_processor_init):
        """Test EQ with single frequency band"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1

        result = processor.apply_eq(audio, freq_bands=[1000], gains=[3], q_factors=[0.7])

        assert result.shape == audio.shape
        assert result.dtype in [np.float32, np.float64]

    def test_apply_eq_multi_band(self, mock_processor_init):
        """Test EQ with multiple frequency bands"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1

        result = processor.apply_eq(
            audio,
            freq_bands=[60, 500, 2000, 8000],
            gains=[3, 0, -2, 1],
            q_factors=[0.7, 0.7, 0.7, 0.7],
        )

        assert result.shape == audio.shape

    def test_apply_compressor(self, mock_processor_init):
        """Test compressor effect"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.5

        result = processor.apply_compressor(audio, threshold=-20, ratio=4)

        assert result.shape == audio.shape

    def test_apply_limiter(self, mock_processor_init):
        """Test limiter effect"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.8

        result = processor.apply_limiter(audio, ceiling=-0.3)

        assert result.shape == audio.shape
        assert np.max(np.abs(result)) <= 1.0

    def test_apply_reverb(self, mock_processor_init):
        """Test applying reverb"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1

        result = processor.apply_reverb(audio, room_size=0.5)

        assert result.shape == audio.shape

    def test_apply_delay(self, mock_processor_init):
        """Test applying delay"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1

        result = processor.apply_delay(audio, delay_time=250)

        assert result.shape == audio.shape

    def test_apply_gate(self, mock_processor_init):
        """Test applying gate"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.01  # Quiet signal

        result = processor.apply_gate(audio, threshold=-40)

        assert result.shape == audio.shape

    def test_apply_deesser(self, mock_processor_init):
        """Test applying deesser"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1

        result = processor.apply_deesser(audio, frequency=7000)

        assert result.shape == audio.shape

    def test_apply_stereo_widener(self, mock_processor_init):
        """Test applying stereo widener"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(2, 48000).astype(np.float32) * 0.1

        result = processor.apply_stereo_widener(audio, width=1.5)

        assert result.shape == audio.shape

    def test_apply_pitch_shift(self, mock_processor_init):
        """Test applying pitch shift"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch("librosa.effects.pitch_shift", return_value=audio):
            result = processor.apply_pitch_shift(audio, semitones=2)
            assert result.shape == audio.shape

    def test_apply_time_stretch(self, mock_processor_init):
        """Test applying time stretch"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch("librosa.effects.time_stretch", return_value=audio):
            result = processor.apply_time_stretch(audio, rate=1.2)
            assert isinstance(result, np.ndarray)

    def test_apply_automation(self, mock_processor_init):
        """Test applying automation"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        automation_points = [(0.0, 0.5), (1.0, 1.0)]
        result = processor.apply_automation(audio, automation_points, "volume")
        assert result.shape == audio.shape

    def test_apply_effect(self, mock_processor_init):
        """Test applying effect from config"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        effect_config = {
            "type": AudioEffect.EQ.value,
            "params": {"freq_bands": [1000], "gains": [3], "q_factors": [0.7]},
        }
        result = processor.apply_effect(audio, effect_config)
        assert result.shape == audio.shape


# ============================================================================
# MIXING TESTS
# ============================================================================


class TestMixing:
    """Test audio mixing operations"""

    def test_mix_tracks(self, mock_processor_init):
        """Test mixing tracks"""
        processor = MultiTrackAudioProcessor()
        track1 = AudioTrack(
            name="Track 1",
            track_type=AudioTrackType.DIALOGUE,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )
        track2 = AudioTrack(
            name="Track 2",
            track_type=AudioTrackType.MUSIC,
            audio_data=np.zeros(48000),
            sample_rate=48000,
        )
        mix = processor.mix_tracks([track1, track2])
        assert mix.shape[0] == 2  # Stereo
        assert mix.shape[1] == 48000

    def test_mix_tracks_mono(self, mock_processor_init):
        """Test mixing mono tracks"""
        processor = MultiTrackAudioProcessor()

        for i in range(3):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}", track_type=AudioTrackType.EFFECTS, audio_data=audio_data
            )

        result = processor.mix_tracks(processor.tracks, normalize=True)

        assert result is not None
        assert result.shape[-1] == 48000


    def test_mix_tracks_with_volume(self, mock_processor_init):
        """Test mixing tracks with different volumes"""
        processor = MultiTrackAudioProcessor()

        tracks = []
        for i, vol in enumerate([1.0, 0.5, 0.25]):
            audio_data = np.random.randn(48000) * 0.1
            track = processor.add_track(
                name=f"track_{i}", track_type=AudioTrackType.DIALOGUE, audio_data=audio_data
            )
            track.volume = vol
            tracks.append(track)

        result = processor.mix_tracks(tracks)

        assert result is not None
        assert not np.isnan(result).any()

    def test_mix_tracks_with_mute(self, mock_processor_init):
        """Test mixing with muted tracks"""
        processor = MultiTrackAudioProcessor()

        for i in range(3):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}", track_type=AudioTrackType.EFFECTS, audio_data=audio_data
            )

        processor.tracks[1].mute = True

        result = processor.mix_tracks(processor.tracks)

        assert result is not None


# ============================================================================
# ADVANCED FEATURES TESTS
# ============================================================================


class TestAdvancedFeatures:
    """Test advanced processing features"""

    def test_normalize_loudness(self, mock_processor_init):
        """Test loudness normalization"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch.object(processor.meter, "integrated_loudness", return_value=-20.0):
            result = processor.normalize_loudness(audio, target_lufs=-23.0)
            assert result.shape == audio.shape

    def test_apply_ducking(self, mock_processor_init):
        """Test audio ducking (sidechain compression)"""
        processor = MultiTrackAudioProcessor()
        audio_data = np.random.randn(48000) * 0.5

        trigger = np.zeros(48000)
        trigger[0:1000] = 1.0  # Trigger for first second

        result = processor.apply_ducking(
            audio_data, trigger, reduction_db=-12, attack_ms=10, release_ms=100
        )

        assert result is not None
        assert len(result) == len(audio_data)

    def test_auto_mix_basic(self, mock_processor_init):
        """Test basic automatic mixing"""
        processor = MultiTrackAudioProcessor()

        for i in range(4):
            audio_data = np.random.randn(48000) * 0.1
            processor.add_track(
                name=f"track_{i}", track_type=AudioTrackType.DIALOGUE, audio_data=audio_data
            )

        result = processor.auto_mix()

        assert result is not None
        assert result.shape[-1] == 48000

        assert not np.isnan(result).any()


# ============================================================================
# EXPORT TESTS
# ============================================================================


class TestExport:
    """Test audio export"""

    def test_export_mix(self, mock_processor_init, tmp_path):
        """Test exporting mix"""
        with patch("soundfile.write") as mock_write:
            processor = MultiTrackAudioProcessor()
            mix = np.random.randn(2, 48000).astype(np.float32) * 0.1
            output_path = tmp_path / "output.wav"
            processor.export_mix(str(output_path), mix)
            mock_write.assert_called_once()


pytestmark = pytest.mark.unit
