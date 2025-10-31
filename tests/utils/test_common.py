"""Tests for utils/common.py"""
import pytest
import numpy as np
from src.utils.common import cos, iou, set_global_seed


class TestCos:
    """Test cosine similarity"""
    
    def test_cos_similar(self):
        """Test cosine similarity with similar vectors"""
        a = np.array([1, 0])
        b = np.array([1, 0])
        assert cos(a, b) == pytest.approx(1.0)
    
    def test_cos_orthogonal(self):
        """Test cosine similarity with orthogonal vectors"""
        a = np.array([1, 0])
        b = np.array([0, 1])
        assert cos(a, b) == pytest.approx(0.0)
    
    def test_cos_dimension_mismatch(self):
        """Test cosine similarity with dimension mismatch"""
        a = np.array([1, 0])
        b = np.array([1, 0, 0])
        assert cos(a, b) == 0.0
    
    def test_cos_zero_vector(self):
        """Test cosine similarity with zero vector"""
        a = np.array([1, 0])
        b = np.array([0, 0])
        assert cos(a, b) == 0.0


class TestIou:
    """Test intersection over union"""
    
    def test_iou_overlapping(self):
        """Test IOU with overlapping ranges"""
        assert iou([0, 10], [5, 15]) == pytest.approx(5.0 / 15.0)
    
    def test_iou_non_overlapping(self):
        """Test IOU with non-overlapping ranges"""
        assert iou([0, 5], [10, 15]) == 0.0
    
    def test_iou_exact_match(self):
        """Test IOU with exact match"""
        assert iou([0, 10], [0, 10]) == 1.0


class TestSetGlobalSeed:
    """Test global seed setting"""
    
    def test_set_global_seed(self):
        """Test setting global seed"""
        set_global_seed(42)
        assert True  # If no exception, success


pytestmark = pytest.mark.unit

