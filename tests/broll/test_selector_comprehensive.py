"""Comprehensive tests for broll/selector.py"""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, mock_open, patch

import numpy as np
import pytest


class TestBrollSelectorInit:
    """Test BrollSelector initialization"""

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4"}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_initialization_success(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test successful BrollSelector initialization"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector(library_manifest="test_manifest.json")

        assert selector is not None
        assert selector.library_manifest == "test_manifest.json"
        assert selector.min_match_rate == 0.65
        assert len(selector.library["clips"]) == 1
        mock_seed.assert_called_once_with(1234)

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("src.broll.selector.os.path.exists", return_value=False)
    def test_initialization_missing_library(self, mock_exists, mock_cache, mock_seed):
        """Test initialization fails when library manifest missing"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        with pytest.raises(FileNotFoundError):
            BrollSelector(library_manifest="nonexistent.json")

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_initialization_empty_library(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test initialization with empty library"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        assert len(selector.library["clips"]) == 0


class TestBrollSelectorSelectBroll:
    """Test select_broll method"""

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4", "tags": ["nature"]}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_select_broll_with_transcript(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test B-roll selection with transcript data"""
        from src.broll.selector import BrollSelector

        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()

        # Deterministic embeddings so cosine similarity = 1.0
        main_emb = np.zeros(768, dtype=np.float32)
        main_emb[0] = 1.0
        text_emb = np.zeros(512, dtype=np.float32)
        text_emb[0] = 1.0

        mock_vjepa.embed_segments.return_value = (
            [
                {"t0": 0.0, "t1": 5.0, "emb": main_emb.tolist()},
                {"t0": 5.0, "t1": 10.0, "emb": main_emb.tolist()},
            ],
            {"duration": 10.0},
        )

        def _encode_text(texts):
            return [text_emb for _ in texts]

        mock_clip.encode_text.side_effect = _encode_text

        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        def _fake_embeddings():
            selector._valid_clip_indices = [0]
            return [text_emb]

        transcript_data = {
            "segments": [
                {"text": "This is a test segment with enough text"},
                {"text": "Another segment for testing purposes"},
            ]
        }

        with patch.object(
            selector, "_get_library_clip_image_embeddings", side_effect=_fake_embeddings
        ):
            result, metrics = selector.select_broll(
                "/test/video.mp4", transcript_data=transcript_data
            )

        assert isinstance(result, dict)
        assert isinstance(metrics, dict)
        assert metrics["successful_matches"] > 0
        assert metrics["meets_requirement"] is True
        assert result["selections"], "Expected at least one B-roll selection"
        first_selection = result["selections"][0]
        assert first_selection["selected_clip"]["id"] == "clip1"

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_select_broll_no_segments(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test B-roll selection when no segments extracted"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()

        # Mock empty segments
        mock_vjepa.embed_segments.return_value = ([], {})

        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()
        result, metrics = selector.select_broll("/test/video.mp4")

        assert "error" in result
        assert metrics["success"] is False

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4"}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_select_broll_no_library_embeddings(
        self, mock_exists, mock_file, mock_cache, mock_seed
    ):
        """Test B-roll selection with no library embeddings"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()

        mock_vjepa.embed_segments.return_value = (
            [{"t0": 0.0, "t1": 5.0, "emb": np.random.rand(768).tolist()}],
            {},
        )
        mock_clip.encode_text.return_value = np.random.rand(5, 512)

        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        # Mock empty library embeddings
        with patch.object(selector, "_get_library_clip_image_embeddings", return_value=[]):
            result, metrics = selector.select_broll("/test/video.mp4")

        assert "error" in result
        assert result["match_rate"] == 0.0
        assert metrics["matches_found"] == 0

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4"}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_select_broll_without_transcript(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test B-roll selection without transcript (uses fallback queries)"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()

        mock_vjepa.embed_segments.return_value = (
            [{"t0": 0.0, "t1": 5.0, "emb": np.random.rand(768).tolist()}],
            {},
        )
        mock_clip.encode_text.return_value = np.random.rand(5, 512)

        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        with patch.object(
            selector, "_get_library_clip_image_embeddings", return_value=[np.random.rand(512)]
        ):
            result, metrics = selector.select_broll("/test/video.mp4", transcript_data=None)

        assert isinstance(result, dict)
        assert isinstance(metrics, dict)


class TestBrollSelectorHelperMethods:
    """Test helper methods"""

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4"}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_safe_cosine_similarity_normal(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test safe cosine similarity with normal vectors"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([1.0, 0.0, 0.0])

        similarity = selector._safe_cosine_similarity(vec1, vec2)

        assert 0.0 <= similarity <= 1.0
        assert similarity == pytest.approx(1.0, rel=1e-5)

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_safe_cosine_similarity_zero_vector(
        self, mock_exists, mock_file, mock_cache, mock_seed
    ):
        """Test safe cosine similarity with zero vectors"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        vec1 = np.array([0.0, 0.0, 0.0])
        vec2 = np.array([1.0, 0.0, 0.0])

        similarity = selector._safe_cosine_similarity(vec1, vec2)

        # Should return 0.0 for zero vectors
        assert similarity == 0.0

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data='{"clips": [{"id": "clip1", "path": "/test/clip1.mp4"}]}',
    )
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_get_library_clip_image_embeddings(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test getting library clip embeddings"""
        from src.broll.selector import BrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()

        # Mock CLIP image encoding
        mock_clip.encode_images.return_value = np.random.rand(1, 512)

        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = BrollSelector()

        # Mock os.path.exists to return True for clip paths
        with patch("src.broll.selector.os.path.exists", return_value=True):
            embeddings = selector._get_library_clip_image_embeddings()

        assert isinstance(embeddings, list)


class TestAdvancedBrollSelector:
    """Test AdvancedBrollSelector class"""

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_advanced_selector_initialization(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test AdvancedBrollSelector initialization"""
        from src.broll.selector import AdvancedBrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = AdvancedBrollSelector()

        assert selector is not None
        assert hasattr(selector, "resolve_api")

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_analyze_context(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test context analysis"""
        from src.broll.selector import AdvancedBrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = AdvancedBrollSelector()

        result = selector.analyze_context("test segment text", 5.0)

        assert isinstance(result, dict)
        assert "keywords" in result
        assert "sentiment" in result
        assert "category" in result

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_match_mood_and_tone(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test mood and tone matching"""
        from src.broll.selector import AdvancedBrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = AdvancedBrollSelector()

        broll_clip = {"tags": ["nature", "peaceful", "calm"]}

        score = selector.match_mood_and_tone(broll_clip, "peaceful")

        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    @patch("src.broll.selector.set_global_seed")
    @patch("src.broll.selector.get_embedder_cache")
    @patch("builtins.open", new_callable=mock_open, read_data='{"clips": []}')
    @patch("src.broll.selector.os.path.exists", return_value=True)
    def test_suggest_placement_timing(self, mock_exists, mock_file, mock_cache, mock_seed):
        """Test placement timing suggestions"""
        from src.broll.selector import AdvancedBrollSelector

        # Mock embedder cache
        mock_cache_instance = MagicMock()
        mock_vjepa = MagicMock()
        mock_clip = MagicMock()
        mock_cache_instance.get_vjepa.return_value = mock_vjepa
        mock_cache_instance.get_clip.return_value = mock_clip
        mock_cache.return_value = mock_cache_instance

        selector = AdvancedBrollSelector()

        transcript_segment = {"start": 5.0, "end": 10.0, "text": "test segment"}

        result = selector.suggest_placement_timing(
            transcript_segment, broll_duration=3.0, main_video_duration=60.0
        )

        assert isinstance(result, dict)
        assert "suggested_start" in result
        assert "suggested_duration" in result
        assert "placement_type" in result


pytestmark = pytest.mark.unit
