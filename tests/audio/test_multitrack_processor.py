"""Tests for audio/multitrack_processor.py"""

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


@pytest.fixture(autouse=True)
def mock_processor_init():
    """Fixture to properly mock MultiTrackAudioProcessor initialization"""
    with (
        patch("src.audio.multitrack_processor.torch.device") as mock_device,
        patch("src.audio.multitrack_processor.torch.cuda.is_available", return_value=False),
        patch("src.audio.multitrack_processor.torch.backends.mps.is_available", return_value=False),
        patch("src.audio.multitrack_processor.NoiseReductionNN") as mock_nn,
        patch("src.audio.multitrack_processor.pyloudnorm.Meter") as mock_meter,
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


class TestAudioTrackType:
    """Test AudioTrackType enum"""

    def test_track_type_values(self):
        """Test track type values"""
        assert AudioTrackType.DIALOGUE.value == "dialogue"
        assert AudioTrackType.MUSIC.value == "music"
        assert AudioTrackType.EFFECTS.value == "effects"
        assert AudioTrackType.AMBIENCE.value == "ambience"


class TestAudioTrack:
    """Test AudioTrack"""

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


class TestMixBus:
    """Test MixBus"""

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


class TestMultiTrackAudioProcessor:
    """Test MultiTrackAudioProcessor"""

    def test_processor_initialization(self, mock_processor_init):
        """Test processor initialization"""
        processor = MultiTrackAudioProcessor(sample_rate=48000)
        assert processor.sample_rate == 48000
        assert processor.target_loudness == -23.0

    def test_add_track_from_file(self, tmp_path):
        """Test adding track from file"""
        with patch("librosa.load") as mock_load:
            mock_load.return_value = (np.zeros(48000), 48000)
            processor = MultiTrackAudioProcessor()
            audio_file = tmp_path / "test.wav"
            audio_file.write_bytes(b"fake")
            track = processor.add_track(str(audio_file), "Test", AudioTrackType.DIALOGUE)
            assert track.name == "Test"
            assert track.track_type == AudioTrackType.DIALOGUE

    def test_create_bus(self):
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

    def test_mix_tracks(self):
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

    def test_apply_eq(self):
        """Test applying EQ"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        result = processor.apply_eq(audio, freq_bands=[1000], gains=[3], q_factors=[0.7])
        assert result.shape == audio.shape

    def test_apply_compressor(self):
        """Test applying compressor"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.5
        result = processor.apply_compressor(audio, threshold=-20, ratio=4)
        assert result.shape == audio.shape

    def test_apply_limiter(self):
        """Test applying limiter"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.8
        result = processor.apply_limiter(audio, ceiling=-0.3)
        assert result.shape == audio.shape
        assert np.max(np.abs(result)) <= 1.0

    def test_apply_reverb(self):
        """Test applying reverb"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        result = processor.apply_reverb(audio, room_size=0.5)
        assert result.shape == audio.shape

    def test_apply_delay(self):
        """Test applying delay"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        result = processor.apply_delay(audio, delay_time=250)
        assert result.shape == audio.shape

    def test_apply_gate(self):
        """Test applying gate"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.01  # Quiet signal
        result = processor.apply_gate(audio, threshold=-40)
        assert result.shape == audio.shape

    def test_apply_deesser(self):
        """Test applying deesser"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        result = processor.apply_deesser(audio, frequency=7000)
        assert result.shape == audio.shape

    def test_apply_stereo_widener(self):
        """Test applying stereo widener"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(2, 48000).astype(np.float32) * 0.1
        result = processor.apply_stereo_widener(audio, width=1.5)
        assert result.shape == audio.shape

    def test_apply_pitch_shift(self):
        """Test applying pitch shift"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch("librosa.effects.pitch_shift", return_value=audio):
            result = processor.apply_pitch_shift(audio, semitones=2)
            assert result.shape == audio.shape

    def test_apply_time_stretch(self):
        """Test applying time stretch"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch("librosa.effects.time_stretch", return_value=audio):
            result = processor.apply_time_stretch(audio, rate=1.2)
            assert isinstance(result, np.ndarray)

    def test_apply_automation(self):
        """Test applying automation"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        automation_points = [(0.0, 0.5), (1.0, 1.0)]
        result = processor.apply_automation(audio, automation_points, "volume")
        assert result.shape == audio.shape

    def test_apply_effect(self):
        """Test applying effect from config"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        effect_config = {
            "type": AudioEffect.EQ.value,
            "params": {"freq_bands": [1000], "gains": [3], "q_factors": [0.7]},
        }
        result = processor.apply_effect(audio, effect_config)
        assert result.shape == audio.shape

    def test_export_mix(self, tmp_path):
        """Test exporting mix"""
        with patch("soundfile.write") as mock_write:
            processor = MultiTrackAudioProcessor()
            mix = np.random.randn(2, 48000).astype(np.float32) * 0.1
            output_path = tmp_path / "output.wav"
            processor.export_mix(str(output_path), mix)
            mock_write.assert_called_once()

    def test_normalize_loudness(self):
        """Test normalizing loudness"""
        processor = MultiTrackAudioProcessor()
        audio = np.random.randn(48000).astype(np.float32) * 0.1
        with patch.object(processor.meter, "integrated_loudness", return_value=-20.0):
            result = processor.normalize_loudness(audio, target_lufs=-23.0)
            assert result.shape == audio.shape


pytestmark = pytest.mark.unit
