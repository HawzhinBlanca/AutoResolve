"""Tests for embedders/clip_embedder.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.embedders.clip_embedder import CLIPEmbedder


class TestCLIPEmbedder:
    """Test CLIPEmbedder"""
    
    def test_initialization(self):
        """Test embedder initialization"""
        with patch('src.embedders.clip_embedder.open_clip.create_model_and_transforms'):
            embedder = CLIPEmbedder()
            
            assert embedder is not None
            assert embedder.device in ["mps", "cpu"]
    
    def test_encode_text(self):
        """Test encoding text"""
        with patch('src.embedders.clip_embedder.open_clip.create_model_and_transforms') as mock_create:
            mock_model = Mock()
            mock_tokenize = Mock(return_value=Mock(to=lambda device: Mock()))
            mock_model.encode_text.return_value = Mock(cpu=lambda: Mock(numpy=lambda: np.array([[0.1, 0.2, 0.3]])))
            
            mock_create.return_value = (mock_model, Mock(), Mock())
            
            embedder = CLIPEmbedder()
            embedder.tokenize = mock_tokenize
            embedder.model = mock_model
            
            result = embedder.encode_text(["test text"])
            
            assert isinstance(result, np.ndarray)
    
    def test_embed_segments_cached(self, tmp_path):
        """Test embedding segments with caching"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.embedders.clip_embedder.open_clip.create_model_and_transforms'), \
             patch('src.embedders.clip_embedder.av.open') as mock_av, \
             patch('src.embedders.clip_embedder.load') as mock_load:
            
            mock_load.return_value = ([{"t0": 0, "t1": 5, "emb": np.zeros(512)}], {})
            
            embedder = CLIPEmbedder()
            
            segments, meta = embedder.embed_segments(str(video))
            
            # Should return cached result
            assert len(segments) > 0


pytestmark = pytest.mark.unit

