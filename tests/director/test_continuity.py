"""Tests for director/continuity.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.director.continuity import ShotList, _similarity, _detect_cuts, detect_shot_boundaries


class TestShotList:
    """Test ShotList"""
    
    def test_shot_list_creation(self):
        """Test creating shot list"""
        shots = ShotList(
            boundaries=[5.0, 10.0],
            shots=[(0.0, 5.0), (5.0, 10.0)],
            transitions=["cut", "dissolve"]
        )
        
        assert len(shots.boundaries) == 2
        assert len(shots.shots) == 2
        assert len(shots.transitions) == 2


class TestSimilarity:
    """Test similarity calculation"""
    
    def test_similarity_similar_vectors(self):
        """Test similarity with similar vectors"""
        emb1 = np.array([1, 0])
        emb2 = np.array([1, 0])
        
        sim = _similarity(emb1, emb2)
        
        assert sim == pytest.approx(1.0)
    
    def test_similarity_orthogonal_vectors(self):
        """Test similarity with orthogonal vectors"""
        emb1 = np.array([1, 0])
        emb2 = np.array([0, 1])
        
        sim = _similarity(emb1, emb2)
        
        assert sim == pytest.approx(0.0)
    
    def test_similarity_zero_vector(self):
        """Test similarity with zero vector"""
        emb1 = np.array([1, 0])
        emb2 = np.array([0, 0])
        
        sim = _similarity(emb1, emb2)
        
        assert sim == 0.0


class TestDetectCuts:
    """Test cut detection"""
    
    def test_detect_cuts(self):
        """Test detecting cuts"""
        similarities = [0.9, 0.8, 0.3, 0.2]  # Drop at index 2
        
        cuts = _detect_cuts(similarities, threshold=0.5)
        
        assert len(cuts) > 0
    
    def test_detect_cuts_empty(self):
        """Test detect cuts with empty input"""
        assert _detect_cuts([], threshold=0.5) == []


class TestDetectShotBoundaries:
    """Test detect_shot_boundaries"""
    
    def test_detect_shot_boundaries(self, tmp_path):
        """Test detecting shot boundaries"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.director.continuity.VJEPAEmbedder') as mock_class:
            mock_instance = Mock()
            mock_instance.embed_segments.return_value = ([], {})
            mock_class.return_value = mock_instance
            
            result = detect_shot_boundaries(str(video))
            
            assert isinstance(result, dict)
            assert "cuts" in result
            assert "boundaries" in result
    
    def test_detect_shot_boundaries_insufficient_segments(self, tmp_path):
        """Test with insufficient segments"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")
        
        with patch('src.director.continuity.VJEPAEmbedder') as mock_class:
            mock_instance = Mock()
            mock_instance.embed_segments.return_value = ([{"emb": [0.1, 0.2]}], {})
            mock_class.return_value = mock_instance
            
            result = detect_shot_boundaries(str(video))
            
            assert result["cuts"] == []
            assert result["boundaries"] == []


pytestmark = pytest.mark.unit

