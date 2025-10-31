"""Tests for routers/analysis.py"""
import pytest
from fastapi import HTTPException
from unittest.mock import Mock, patch
from src.routers.analysis import (
    FilePath, SilenceResponse, SceneCutsResponse, AsrResponse,
    validate_file_path, analyze_silence, analyze_scenes, automatic_speech_recognition
)


class TestFilePath:
    """Test FilePath model"""
    
    def test_file_path_creation(self):
        """Test creating FilePath"""
        fp = FilePath(path="/test/video.mp4")
        assert fp.path == "/test/video.mp4"


class TestValidateFilePath:
    """Test validate_file_path"""
    
    def test_validate_existing_file(self, tmp_path):
        """Test validating existing file"""
        test_file = tmp_path / "test.mp4"
        test_file.write_bytes(b"fake video")
        
        result = validate_file_path(str(test_file))
        assert result is True
    
    def test_validate_nonexistent_file(self):
        """Test validating nonexistent file raises error"""
        with pytest.raises(HTTPException) as exc_info:
            validate_file_path("nonexistent.mp4")
        
        assert exc_info.value.status_code == 400


@pytest.mark.asyncio
class TestAnalyzeSilence:
    """Test analyze_silence endpoint"""
    
    @pytest.fixture
    def mock_file(self, tmp_path):
        """Create mock video file"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        return str(video)
    
    async def test_analyze_silence(self, mock_file):
        """Test analyzing silence"""
        with patch('src.routers.analysis.SilenceRemover') as mock_class:
            mock_remover = Mock()
            mock_remover.remove_silence.return_value = ({
                "keep_windows": [{"start": 0.0, "end": 5.0}, {"start": 10.0, "end": 15.0}]
            }, {})
            mock_class.return_value = mock_remover
            
            result = await analyze_silence(FilePath(path=mock_file))
            
            assert isinstance(result, SilenceResponse)
            assert len(result.ranges) == 2
            assert result.ranges[0].s == 0.0
            assert result.ranges[0].e == 5.0
    
    async def test_analyze_silence_empty_result(self, mock_file):
        """Test analyzing silence with empty result"""
        with patch('src.routers.analysis.SilenceRemover') as mock_class:
            mock_remover = Mock()
            mock_remover.remove_silence.return_value = ({"keep_windows": []}, {})
            mock_class.return_value = mock_remover
            
            result = await analyze_silence(FilePath(path=mock_file))
            
            assert isinstance(result, SilenceResponse)
            assert len(result.ranges) == 0


@pytest.mark.asyncio
class TestAnalyzeScenes:
    """Test analyze_scenes endpoint"""
    
    @pytest.fixture
    def mock_file(self, tmp_path):
        """Create mock video file"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        return str(video)
    
    async def test_analyze_scenes(self, mock_file):
        """Test analyzing scenes"""
        with patch('src.routers.analysis.detect_scenes_from_video') as mock_detect:
            mock_detect.return_value = [5.0, 10.0, 15.0]
            
            result = await analyze_scenes(FilePath(path=mock_file))
            
            assert isinstance(result, SceneCutsResponse)
            assert len(result.cuts) == 3
            assert result.cuts == [5.0, 10.0, 15.0]


@pytest.mark.asyncio
class TestAutomaticSpeechRecognition:
    """Test ASR endpoint"""
    
    @pytest.fixture
    def mock_file(self, tmp_path):
        """Create mock audio file"""
        audio = tmp_path / "test.mp3"
        audio.write_bytes(b"fake audio")
        return str(audio)
    
    async def test_asr(self, mock_file):
        """Test ASR"""
        with patch('src.routers.analysis.transcribe_audio') as mock_transcribe:
            mock_transcribe.return_value = {
                "segments": [
                    {"t0": 0.0, "t1": 2.0, "text": "Hello world", "confidence": 0.9}
                ]
            }
            
            result = await automatic_speech_recognition(FilePath(path=mock_file))
            
            assert isinstance(result, AsrResponse)
            assert len(result.words) == 1
            assert result.words[0].text == "Hello world"
    
    async def test_asr_with_avg_logprob(self, mock_file):
        """Test ASR with avg_logprob instead of confidence"""
        with patch('src.routers.analysis.transcribe_audio') as mock_transcribe:
            mock_transcribe.return_value = {
                "segments": [
                    {"t0": 0.0, "t1": 2.0, "text": "Hello", "avg_logprob": -0.5}
                ]
            }
            
            result = await automatic_speech_recognition(FilePath(path=mock_file))
            
            assert isinstance(result, AsrResponse)
            assert len(result.words) == 1
            assert 0.0 <= result.words[0].conf <= 1.0
    
    async def test_asr_no_confidence(self, mock_file):
        """Test ASR with no confidence info"""
        with patch('src.routers.analysis.transcribe_audio') as mock_transcribe:
            mock_transcribe.return_value = {
                "segments": [
                    {"t0": 0.0, "t1": 2.0, "text": "Hello"}
                ]
            }
            
            result = await automatic_speech_recognition(FilePath(path=mock_file))
            
            assert isinstance(result, AsrResponse)
            assert len(result.words) == 1
            assert result.words[0].conf == 0.0  # No confidence available


pytestmark = pytest.mark.unit

