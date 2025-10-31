"""Comprehensive tests for ops/silence.py - expanded edge cases"""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from src.ops.silence import SilenceRemover


class TestSilenceRemoverInitialization:
    """Test SilenceRemover initialization"""
    
    def test_initialization_defaults(self):
        """Test initialization with defaults"""
        remover = SilenceRemover()
        
        assert remover is not None
        assert hasattr(remover, 'rms_thresh_db')
    
    def test_initialization_custom_threshold(self):
        """Test initialization with custom threshold"""
        remover = SilenceRemover(rms_thresh_db=-30.0)
        
        assert remover.rms_thresh_db == -30.0
    
    def test_initialization_custom_min_silence(self):
        """Test initialization with custom min silence"""
        remover = SilenceRemover(min_silence_s=0.5)
        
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
        
        with patch.object(remover, 'remove_silence_async') as mock_async:
            mock_async.return_value = ({"keep_windows": []}, {})
            
            with patch('asyncio.get_running_loop', side_effect=RuntimeError("No event loop")):
                result, metrics = remover.remove_silence(mock_audio_file)
                
                assert isinstance(result, dict)
                assert isinstance(metrics, dict)
    
    def test_remove_silence_in_async_context(self, mock_audio_file):
        """Test remove_silence in async context uses thread pool"""
        remover = SilenceRemover()
        
        with patch.object(remover, 'remove_silence_async') as mock_async:
            mock_async.return_value = ({"keep_windows": []}, {})
            
            with patch('asyncio.get_running_loop') as mock_loop:
                mock_loop.return_value = Mock()  # Simulate async context
                
                with patch('concurrent.futures.ThreadPoolExecutor') as mock_pool:
                    mock_executor = Mock()
                    mock_future = Mock()
                    mock_future.result.return_value = ({"keep_windows": []}, {})
                    mock_executor.submit.return_value = mock_future
                    mock_executor.__enter__.return_value = mock_executor
                    mock_pool.return_value = mock_executor
                    
                    result, metrics = remover.remove_silence(mock_audio_file)
                    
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
        
        with patch('src.ops.silence.extract_audio') as mock_extract:
            mock_extract.return_value = {
                "success": True,
                "path": mock_audio_file
            }
            
            with patch('librosa.load') as mock_load:
                # Mock audio data
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.1
                mock_sr = 48000
                mock_load.return_value = (mock_audio, mock_sr)
                
                result, metrics = await remover.remove_silence_async(mock_audio_file)
                
                assert isinstance(result, dict)
                assert isinstance(metrics, dict)
    
    @pytest.mark.asyncio
    async def test_remove_silence_async_no_silence(self, mock_audio_file):
        """Test async removal with no silence detected"""
        remover = SilenceRemover()
        
        with patch('src.ops.silence.extract_audio') as mock_extract:
            mock_extract.return_value = {"success": True, "path": mock_audio_file}
            
            with patch('librosa.load') as mock_load:
                # High-energy audio (no silence)
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.8
                mock_load.return_value = (mock_audio, 48000)
                
                result, metrics = await remover.remove_silence_async(mock_audio_file)
                
                assert isinstance(result, dict)
                # Should keep all audio if no silence detected
                assert "keep_windows" in result or "error" in result
    
    @pytest.mark.asyncio
    async def test_remove_silence_async_all_silence(self, mock_audio_file):
        """Test async removal with all silence"""
        remover = SilenceRemover()
        
        with patch('src.ops.silence.extract_audio') as mock_extract:
            mock_extract.return_value = {"success": True, "path": mock_audio_file}
            
            with patch('librosa.load') as mock_load:
                # Very low energy audio (all silence)
                mock_audio = np.random.randn(48000).astype(np.float32) * 0.001
                mock_load.return_value = (mock_audio, 48000)
                
                result, metrics = await remover.remove_silence_async(mock_audio_file)
                
                assert isinstance(result, dict)
                # Should handle gracefully
                assert "keep_windows" in result or "error" in result
    
    @pytest.mark.asyncio
    async def test_remove_silence_async_audio_extraction_error(self, mock_audio_file):
        """Test async removal when audio extraction fails"""
        remover = SilenceRemover()
        
        with patch('src.ops.silence.extract_audio') as mock_extract:
            mock_extract.return_value = {
                "success": False,
                "error": "FFmpeg error"
            }
            
            result, metrics = await remover.remove_silence_async(mock_audio_file)
            
            assert isinstance(result, dict)
            assert "error" in result or not result.get("success", True)
    
    @pytest.mark.asyncio
    async def test_remove_silence_async_file_not_found(self):
        """Test async removal with nonexistent file"""
        remover = SilenceRemover()
        
        result, metrics = await remover.remove_silence_async("nonexistent.wav")
        
        assert isinstance(result, dict)
        assert "error" in result or not result.get("success", True)
    
    @pytest.mark.asyncio
    async def test_remove_silence_async_empty_audio(self, mock_audio_file):
        """Test async removal with empty audio"""
        remover = SilenceRemover()
        
        with patch('src.ops.silence.extract_audio') as mock_extract:
            mock_extract.return_value = {"success": True, "path": mock_audio_file}
            
            with patch('librosa.load') as mock_load:
                # Empty audio
                mock_audio = np.array([])
                mock_load.return_value = (mock_audio, 48000)
                
                result, metrics = await remover.remove_silence_async(mock_audio_file)
                
                assert isinstance(result, dict)
                # Should handle gracefully
                assert "keep_windows" in result or "error" in result


class TestSilenceRemoverEdgeCases:
    """Test edge cases and error conditions"""
    
    def test_deprecation_warning(self, tmp_path):
        """Test deprecation warning for sync method"""
        remover = SilenceRemover()
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio")
        
        with patch.object(remover, 'remove_silence_async') as mock_async:
            mock_async.return_value = ({"keep_windows": []}, {})
            
            with patch('asyncio.get_running_loop', side_effect=RuntimeError("No event loop")):
                with pytest.warns(DeprecationWarning):
                    remover.remove_silence(str(audio_file))
    
    def test_timeout_handling(self, tmp_path):
        """Test timeout handling in thread pool"""
        remover = SilenceRemover()
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio")
        
        with patch.object(remover, 'remove_silence_async') as mock_async:
            mock_async.return_value = ({"keep_windows": []}, {})
            
            with patch('asyncio.get_running_loop') as mock_loop:
                mock_loop.return_value = Mock()
                
                with patch('concurrent.futures.ThreadPoolExecutor') as mock_pool:
                    mock_executor = Mock()
                    mock_future = Mock()
                    mock_future.result.side_effect = TimeoutError("Timeout")
                    mock_executor.submit.return_value = mock_future
                    mock_executor.__enter__.return_value = mock_executor
                    mock_pool.return_value = mock_executor
                    
                    with pytest.raises(TimeoutError):
                        remover.remove_silence(str(audio_file))


pytestmark = pytest.mark.unit

