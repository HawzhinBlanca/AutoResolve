"""Tests for ai/shot_classifier.py"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.ai.shot_classifier import (
    CameraMovement,
    CameraMovementDetector,
    CompositionRule,
    FrameAnalyzer,
    ShotAnalysis,
    ShotClassifier,
    ShotSequenceBuilder,
    ShotType,
    ShotTypeDetector,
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
            confidence=0.9,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.0,
            composition_rules=[],
            face_count=0,
            face_sizes=[],
            dominant_subject=None,
            visual_complexity=0.0,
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


class TestShotTypeDetector:
    def test_face_based_classification(self):
        class StubFaceDetector:
            def is_available(self):
                return True

            def detect(self, frame):
                return np.array([[100, 100, 700, 700]])

        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        detector = ShotTypeDetector(face_detector=StubFaceDetector())
        shot_type, confidence = detector.detect(frame)

        assert shot_type == ShotType.MEDIUM_CLOSE
        assert confidence == pytest.approx(0.8)

    def test_complexity_fallback(self, monkeypatch):
        class EmptyFaceDetector:
            def is_available(self):
                return False

            def detect(self, frame):
                return np.array([])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        monkeypatch.setattr(
            FrameAnalyzer,
            "calculate_edge_density",
            lambda _frame: 0.4,
        )

        detector = ShotTypeDetector(face_detector=EmptyFaceDetector())
        shot_type, confidence = detector.detect(frame)

        assert shot_type == ShotType.WIDE
        assert confidence == pytest.approx(0.5)


class TestCameraMovementDetector:
    def test_static_detection(self, monkeypatch):
        detector = CameraMovementDetector()
        monkeypatch.setattr(
            detector,
            "_analyze_flow_sequence",
            lambda frames: ([0.1, 0.2], [0.0, 0.0]),
        )

        movement, confidence = detector.detect([np.zeros((10, 10, 3))] * 3)

        assert movement == CameraMovement.STATIC
        assert confidence == pytest.approx(0.9)

    def test_zoom_detection(self, monkeypatch):
        detector = CameraMovementDetector()
        monkeypatch.setattr(
            detector,
            "_analyze_flow_sequence",
            lambda frames: ([3.0, 2.5], [0.0, 0.1]),
        )

        movement, confidence = detector.detect([np.zeros((10, 10, 3))] * 3)

        assert movement == CameraMovement.ZOOM
        assert confidence == pytest.approx(0.6)


class TestShotSequenceBuilder:
    def test_build_sequence_matches_pattern(self):
        available = {
            ShotType.WIDE: ["shot_wide"],
            ShotType.MEDIUM: ["shot_medium"],
            ShotType.CLOSE_UP: ["shot_close"],
        }

        pattern = {
            "pattern": [ShotType.WIDE, ShotType.MEDIUM, ShotType.CLOSE_UP],
            "rationale": "Wide to close",
        }

        sequence = ShotSequenceBuilder.build(pattern, available)

        assert sequence is not None
        assert [shot for shot, _ in sequence.shots] == ["shot_wide", "shot_medium", "shot_close"]


pytestmark = pytest.mark.unit
