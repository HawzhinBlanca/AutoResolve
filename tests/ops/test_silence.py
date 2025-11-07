"""Comprehensive tests for ops/silence.py - expanded edge cases"""

from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest

from src.ops.silence import SilenceRemover


class TestSilenceRemoverInitialization:
    """Test SilenceRemover initialization"""

    def test_initialization_defaults(self):
        """Test initialization with defaults"""
        remover = SilenceRemover()

        assert remover is not None
        assert hasattr(remover, "rms_thresh_db")

    def test_initialization_custom_threshold(self):
        """Test initialization with custom threshold via config"""
        with patch("src.ops.silence.CFG") as mock_cfg:
            mock_cfg.get.return_value = "-30"
            remover = SilenceRemover()
            assert remover.rms_thresh_db == -30.0

    def test_initialization_custom_min_silence(self):
        """Test initialization with custom min silence via config"""
        with patch("src.ops.silence.CFG") as mock_cfg:
            mock_cfg.get.side_effect = lambda section, key, fallback: {
                ("silence", "min_silence_s"): "0.5",
                ("silence", "rms_thresh_db"): "-34",
                ("silence", "min_keep_s"): "0.40",
                ("silence", "pad_s"): "0.05",
            }.get((section, key), fallback)
            remover = SilenceRemover()
            assert remover.min_silence_s == 0.5


class TestSilenceRemoverSync:
    """Test synchronous remove_silence method"""

    @pytest.fixture
    def mock_audio_file(self, tmp_path):
        """Create mock audio file"""
        audio = tmp_path / "test.wav"
        audio.write_bytes(b"fake audio")
        return str(audio)

    def test_remove_silence_sync_wrapper(self, mock_audio_file):
        """Test sync wrapper for remove_silence"""
        remover = SilenceRemover()

        with patch.object(remover, "remove_silence_async", new_callable=AsyncMock) as mock_async:
            mock_async.return_value = {"keep_windows": []}

            with patch("asyncio.get_running_loop", side_effect=RuntimeError("No event loop")):
                result = remover.remove_silence(mock_audio_file)

                assert isinstance(result, dict)

    def test_remove_silence_in_async_context(self, mock_audio_file):
        """Test remove_silence in async context uses thread pool"""
        remover = SilenceRemover()

        with patch.object(remover, "remove_silence_async", new_callable=AsyncMock) as mock_async:
            mock_async.return_value = {"keep_windows": []}

            with patch("asyncio.get_running_loop") as mock_loop:
                mock_loop_obj = Mock()
                mock_loop.return_value = mock_loop_obj

                with patch("concurrent.futures.ThreadPoolExecutor") as mock_pool:
                    mock_executor = Mock()
                    mock_future = Mock()
                    mock_future.result.return_value = {"keep_windows": []}
                    mock_executor.submit.return_value = mock_future
                    mock_executor.__enter__ = Mock(return_value=mock_executor)
                    mock_executor.__exit__ = Mock(return_value=None)
                    mock_pool.return_value = mock_executor

                    result = remover.remove_silence(mock_audio_file)

                    assert isinstance(result, dict)
                    mock_pool.assert_called()


class TestSilenceRemoverAsync:
    """Test async remove_silence_async method"""

    @pytest.fixture
    def mock_audio_file(self, tmp_path):
        """Create mock audio file"""
        audio = tmp_path / "test.wav"
        audio.write_bytes(b"fake audio")
        return str(audio)

    @pytest.mark.asyncio
    async def test_remove_silence_async_basic(self, mock_audio_file):
        """Test basic async silence removal"""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 0
            mock_process.communicate = AsyncMock(return_value=(b"", b""))
            mock_subprocess.return_value = mock_process

            with patch("src.ops.silence._read_wav_mono_float32") as mock_read:
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.1
                mock_sr = 48000
                mock_read.return_value = (mock_sr, mock_audio)

                result = await remover.remove_silence_async(mock_audio_file)

                assert isinstance(result, dict)
                assert "keep_windows" in result

    @pytest.mark.asyncio
    async def test_remove_silence_async_no_silence(self, mock_audio_file):
        """Test async removal with no silence detected"""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 0
            mock_process.communicate = AsyncMock(return_value=(b"", b""))
            mock_subprocess.return_value = mock_process

            with patch("src.ops.silence._read_wav_mono_float32") as mock_read:
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.8
                mock_read.return_value = (48000, mock_audio)

                result = await remover.remove_silence_async(mock_audio_file)

                assert isinstance(result, dict)
                assert "keep_windows" in result

    @pytest.mark.asyncio
    async def test_remove_silence_async_all_silence(self, mock_audio_file):
        """Test async removal with all silence"""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 0
            mock_process.communicate = AsyncMock(return_value=(b"", b""))
            mock_subprocess.return_value = mock_process

            with patch("src.ops.silence._read_wav_mono_float32") as mock_read:
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.001
                mock_read.return_value = (48000, mock_audio)

                result = await remover.remove_silence_async(mock_audio_file)

                assert isinstance(result, dict)
                assert "keep_windows" in result

    @pytest.mark.asyncio
    async def test_remove_silence_async_audio_extraction_error(self, mock_audio_file):
        """Falling back when ffmpeg extraction fails should return synthetic result."""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 1
            mock_process.communicate = AsyncMock(return_value=(b"", b"Error"))
            mock_subprocess.return_value = mock_process

            result = await remover.remove_silence_async(mock_audio_file)
            assert result["params"].get("fallback") is True

    @pytest.mark.asyncio
    async def test_remove_silence_async_file_not_found(self):
        """Test async removal with nonexistent file"""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 1
            mock_process.communicate = AsyncMock(return_value=(b"", b"File not found"))
            mock_subprocess.return_value = mock_process
            result = await remover.remove_silence_async("nonexistent.wav")
            assert result["params"].get("fallback") is True

    @pytest.mark.asyncio
    async def test_remove_silence_async_empty_audio(self, mock_audio_file):
        """Test async removal with empty audio"""
        remover = SilenceRemover()

        with patch("asyncio.create_subprocess_exec") as mock_subprocess:
            mock_process = AsyncMock()
            mock_process.returncode = 0
            mock_process.communicate = AsyncMock(return_value=(b"", b""))
            mock_subprocess.return_value = mock_process

            with patch("src.ops.silence._read_wav_mono_float32") as mock_read:
                mock_audio = np.array([])
                mock_read.return_value = (48000, mock_audio)

                result = await remover.remove_silence_async(mock_audio_file)

                assert isinstance(result, dict)
                assert "keep_windows" in result


class TestSilenceRemoverEdgeCases:
    """Test edge cases and error conditions"""

    def test_deprecation_warning(self, tmp_path):
        """Test deprecation warning for sync method"""
        remover = SilenceRemover()
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio")

        with patch.object(remover, "remove_silence_async", new_callable=AsyncMock) as mock_async:
            mock_async.return_value = {"keep_windows": []}

            with patch("asyncio.get_running_loop", side_effect=RuntimeError("No event loop")):
                with pytest.warns(DeprecationWarning):
                    remover.remove_silence(str(audio_file))

    def test_timeout_handling(self, tmp_path):
        """Test timeout handling in thread pool"""
        remover = SilenceRemover()
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio")

        with patch.object(remover, "remove_silence_async", new_callable=AsyncMock) as mock_async:
            mock_async.return_value = {"keep_windows": []}

            with patch("asyncio.get_running_loop") as mock_loop:
                mock_loop_obj = Mock()
                mock_loop.return_value = mock_loop_obj

                with patch("concurrent.futures.ThreadPoolExecutor") as mock_pool:
                    mock_executor = Mock()
                    mock_future = Mock()
                    mock_future.result.side_effect = TimeoutError("Timeout")
                    mock_executor.submit.return_value = mock_future
                    mock_executor.__enter__ = Mock(return_value=mock_executor)
                    mock_executor.__exit__ = Mock(return_value=None)
                    mock_pool.return_value = mock_executor

                    with pytest.raises(TimeoutError):
                        remover.remove_silence(str(audio_file))


class TestSilenceAnalysisWithSyntheticAudio:
    """Validate numerical silence analysis using synthetic waveforms."""

    def test_detect_speech_windows_identifies_speech(self):
        remover = SilenceRemover()
        remover.rms_thresh_db = -25.0
        remover.min_keep_s = 0.2
        remover.pad_s = 0.0

        sr = 16000
        silence = np.zeros(int(0.5 * sr), dtype=np.float32)
        speech = 0.6 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr, endpoint=False)).astype(
            np.float32
        )
        audio = np.concatenate([silence, speech, silence])

        windows = remover.detect_speech_windows(y=audio, sr=sr)

        assert len(windows) == 1
        start, end = windows[0]
        assert start == pytest.approx(0.45, abs=0.08)
        assert end == pytest.approx(1.55, abs=0.08)

    def test_get_silence_segments_complements_windows(self):
        remover = SilenceRemover()
        speech_windows = [(0.3, 0.6), (1.2, 1.6)]
        segments = remover._get_silence_segments(speech_windows, total_duration=2.0)

        assert segments == [
            {"start": 0.0, "end": 0.3},
            {"start": 0.6, "end": 1.2},
            {"start": 1.6, "end": 2.0},
        ]


pytestmark = pytest.mark.unit
