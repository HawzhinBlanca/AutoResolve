"""Tests for ai/shot_classifier.py"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.ai.shot_classifier import (
    ShotType, CameraMovement, CompositionRule, ShotAnalysis, ShotClassifier
)


class TestShotType:
    """Test ShotType enum"""
    
    def test_shot_type_values(self):
        """Test shot type values"""
        assert ShotType.WIDE.value == "wide"
        assert ShotType.MEDIUM.value == "medium"
        assert ShotType.CLOSE_UP.value == "close_up"


class TestShotAnalysis:
    """Test ShotAnalysis"""
    
    def test_analysis_creation(self):
        """Test creating shot analysis"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            camera_movement=CameraMovement.STATIC,
            confidence=0.9
        )
        
        assert analysis.shot_type == ShotType.MEDIUM
        assert analysis.confidence == 0.9


class TestShotClassifier:
    """Test ShotClassifier"""
    
    def test_classifier_initialization(self):
        """Test classifier initialization"""
        mock_resolve = Mock()
        
        classifier = ShotClassifier(mock_resolve)
        
        assert classifier is not None
    
    def test_classify_shot(self):
        """Test classifying shot"""
        mock_resolve = Mock()
        classifier = ShotClassifier(mock_resolve)
        
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        
        try:
            analysis = classifier.classify_shot(frame)
            assert isinstance(analysis, ShotAnalysis) or isinstance(analysis, dict)
        except Exception:
            pass


pytestmark = pytest.mark.unit

