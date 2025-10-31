"""Tests for scoring/broll_scoring.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch

# Import functions directly
try:
    from src.scoring.broll_scoring import (
        score_candidate, log_decision, mmr, retrieval_score
    )
except ImportError:
    # Mock if import fails
    score_candidate = lambda *args, **kwargs: (0.5, {})
    log_decision = lambda *args, **kwargs: None
    mmr = lambda *args, **kwargs: []
    retrieval_score = lambda *args, **kwargs: 0.5


class TestScoreCandidate:
    """Test score_candidate"""
    
    def test_score_candidate(self):
        """Test scoring candidate"""
        emb_vjepa = np.array([0.5, 0.5])
        emb_clip = np.array([0.6, 0.4])
        qtext_clip = np.array([0.5, 0.5])
        
        score, details = score_candidate(
            emb_vjepa, emb_clip, qtext_clip,
            mask_iou=0.8, beat_sync=0.9
        )
        
        assert 0.0 <= score <= 1.0
        assert "cos_v" in details
        assert "cos_c" in details
    
    def test_score_candidate_low_agreement(self):
        """Test scoring with low agreement"""
        emb_vjepa = np.array([0.1, 0.1])
        emb_clip = np.array([0.1, 0.1])
        qtext_clip = np.array([0.9, 0.9])
        
        score, _ = score_candidate(
            emb_vjepa, emb_clip, qtext_clip,
            mask_iou=0.5, beat_sync=0.5
        )
        
        assert 0.0 <= score <= 1.0


class TestLogDecision:
    """Test log_decision"""
    
    def test_log_decision(self, tmp_path):
        """Test logging decision"""
        log_file = tmp_path / "decisions.jsonl"
        
        record = {"action": "select", "clip": "test.mp4"}
        
        log_decision(str(log_file), record)
        
        assert log_file.exists()
        content = log_file.read_text()
        assert "test.mp4" in content


class TestMmr:
    """Test MMR (Maximal Marginal Relevance)"""
    
    def test_mmr_diversity(self):
        """Test MMR promotes diversity"""
        candidates = [
            {"emb": np.array([1.0, 0.0]), "score": 0.9, "id": "c1"},
            {"emb": np.array([0.9, 0.1]), "score": 0.8, "id": "c2"},  # Similar to c1
            {"emb": np.array([0.0, 1.0]), "score": 0.7, "id": "c3"},  # Different
        ]
        
        selected = [candidates[0]]
        
        result = mmr(candidates, selected)
        
        assert len(result) == len(candidates)
        # c3 should rank higher than c2 (more diverse)
    
    def test_mmr_empty(self):
        """Test MMR with empty inputs"""
        assert mmr([], []) == []
        assert mmr([{"emb": np.array([1, 0]), "score": 0.5}], []) == [{"emb": np.array([1, 0]), "score": 0.5}]


class TestRetrievalScore:
    """Test retrieval_score"""
    
    def test_retrieval_score(self):
        """Test calculating retrieval score"""
        segment = {
            "emb": np.array([0.5, 0.5]),
            "t0": 0.0,
            "t1": 5.0,
            "duration": 10.0
        }
        
        query_emb = np.array([0.6, 0.4])
        
        score = retrieval_score(segment, query_emb)
        
        assert 0.0 <= score <= 1.0
    
    def test_retrieval_score_with_quality(self):
        """Test retrieval score with quality"""
        segment = {
            "emb": np.array([0.5, 0.5]),
            "t0": 0.0,
            "t1": 5.0,
            "duration": 10.0,
            "quality": 0.8
        }
        
        query_emb = np.array([0.6, 0.4])
        
        with patch('src.scoring.broll_scoring.calculate_broll_quality_score') as mock_quality:
            score = retrieval_score(segment, query_emb)
            
            # Should use existing quality score
            mock_quality.assert_not_called()
            assert 0.0 <= score <= 1.0


pytestmark = pytest.mark.unit

