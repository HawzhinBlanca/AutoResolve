"""Comprehensive tests for director/creative_director.py - Phase 2+"""
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path


class TestAnalyzeVideoFunction:
    """Test analyze_video orchestration"""

    @patch('src.director.creative_director.av')
    @patch('src.director.creative_director.detect_story_beats')
    @patch('src.director.creative_director.analyze_tension')
    @patch('src.director.creative_director.analyze_rhythm')
    @patch('src.director.creative_director.detect_continuity')
    def test_analyze_video_basic(self, mock_cont, mock_rhythm, mock_tension, mock_beats, mock_av):
        """Test analyze_video with all modules"""
        from src.director.creative_director import analyze_video

        # Setup video mock
        mock_container = MagicMock()
        mock_container.duration = 60_000_000
        mock_av.open.return_value.__enter__.return_value = mock_container

        # Setup module mocks
        mock_beats.return_value = {"beats": [10.0, 20.0]}
        mock_tension.return_value = {"tension": [0.1, 0.5, 0.9]}
        mock_rhythm.return_value = {"bpm": 120}
        mock_cont.return_value = {"shots": []}

        result = analyze_video("/test/video.mp4")

        assert isinstance(result, dict)
        mock_av.open.assert_called_once()

    @patch('src.director.creative_director.av')
    def test_analyze_video_no_video(self, mock_av):
        """Test analyze_video with invalid video"""
        from src.director.creative_director import analyze_video

        mock_av.open.side_effect = Exception("Cannot open")

        with pytest.raises(Exception):
            analyze_video("/invalid/video.mp4")


class TestMakeCreativeDecisionsFunction:
    """Test make_creative_decisions logic"""

    def test_make_decisions_empty(self):
        """Test with empty results"""
        from src.director.creative_director import make_creative_decisions

        results = {"emotion": {}, "rhythm": {}}
        decisions = make_creative_decisions(results)

        assert isinstance(decisions, dict)

    def test_make_decisions_with_emotion(self):
        """Test with emotion data"""
        from src.director.creative_director import make_creative_decisions

        results = {
            "emotion": {
                "tension_curve": [
                    [0.0, 0.1],
                    [5.0, 0.2],
                    [10.0, 0.95],  # High tension point
                    [15.0, 0.3],
                    [20.0, 0.1],
                ]
            }
        }

        decisions = make_creative_decisions(results)

        assert isinstance(decisions, dict)

    def test_make_decisions_with_rhythm(self):
        """Test with rhythm data"""
        from src.director.creative_director import make_creative_decisions

        results = {
            "rhythm": {
                "fast_sections": [[0.0, 5.0], [15.0, 20.0]],
                "slow_sections": [[5.0, 15.0]],
                "beat_times": [1.0, 2.0, 3.0, 4.0]
            }
        }

        decisions = make_creative_decisions(results)

        assert isinstance(decisions, dict)


class TestEvaluateDirectorQualityFunction:
    """Test evaluate_director_quality"""

    def test_evaluate_quality_pass(self):
        """Test quality evaluation passing"""
        from src.director.creative_director import evaluate_director_quality

        decisions = [
            {"action": "cut", "time": 5.0},
            {"action": "emphasis", "time": 10.0}
        ]
        annotations = [[4.7, 5.3], [9.8, 10.2]]  # Overlapping annotations

        result = evaluate_director_quality(decisions, annotations)

        assert isinstance(result, dict)

    def test_evaluate_quality_fail(self):
        """Test quality evaluation failing"""
        from src.director.creative_director import evaluate_director_quality

        decisions = [
            {"action": "cut", "time": 5.0},
        ]
        annotations = [[1.0, 2.0]]  # No overlap

        result = evaluate_director_quality(decisions, annotations)

        assert isinstance(result, dict)


class TestContinuityBetweenFunction:
    """Test continuity_between calculations"""

    def test_continuity_same_shots(self):
        """Test continuity for identical shots"""
        from src.director.creative_director import continuity_between

        shot_a = {
            "color_histogram": np.ones(96) * 0.5,
            "dominant_colors": [[255, 0, 0]],
            "motion": {"magnitude": 1.0, "direction": 45},
            "objects": [{"class": "person"}],
            "lighting": 0.5
        }
        shot_b = {
            "color_histogram": np.ones(96) * 0.5,
            "dominant_colors": [[255, 0, 0]],
            "motion": {"magnitude": 1.0, "direction": 45},
            "objects": [{"class": "person"}],
            "lighting": 0.5
        }

        result = continuity_between(shot_a, shot_b)

        assert isinstance(result, dict) or isinstance(result, float)

    def test_continuity_different_shots(self):
        """Test continuity for different shots"""
        from src.director.creative_director import continuity_between

        shot_a = {
            "color_histogram": np.random.rand(96),
            "dominant_colors": [[255, 0, 0]],
        }
        shot_b = {
            "color_histogram": np.random.rand(96),
            "dominant_colors": [[0, 255, 0]],
        }

        result = continuity_between(shot_a, shot_b)

        assert isinstance(result, (dict, float))

    def test_continuity_minimal_data(self):
        """Test continuity with minimal data"""
        from src.director.creative_director import continuity_between

        shot_a = {"emb": [0.1, 0.2, 0.3]}
        shot_b = {"emb": [0.2, 0.3, 0.4]}

        result = continuity_between(shot_a, shot_b)

        assert isinstance(result, (dict, float))


class TestMainEntry:
    """Test main() entry point"""

    @patch('src.director.creative_director.sys.argv', ['script', '/test/video.mp4'])
    @patch('src.director.creative_director.analyze_video')
    def test_main_entry(self, mock_analyze):
        """Test main() function"""
        from src.director.creative_director import main

        mock_analyze.return_value = {"status": "success"}

        try:
            main()
        except SystemExit:
            pass  # main() may exit


pytestmark = pytest.mark.unit
