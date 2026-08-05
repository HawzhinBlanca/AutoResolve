"""Tests for embedders/clip_embedder.py"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.embedders.clip_embedder import CLIPEmbedder


class TestCLIPEmbedder:
    """Test CLIPEmbedder"""

    def test_initialization(self):
        """Test embedder initialization"""
        with (
            patch("src.embedders.clip_embedder._SKIP_EMBEDDERS", False),
            patch("src.embedders.clip_embedder.open_clip", create=True) as mock_open_clip,
            patch("src.embedders.clip_embedder.torch", create=True),
        ):
            mock_open_clip.create_model_and_transforms.return_value = (Mock(), Mock(), Mock())
            embedder = CLIPEmbedder()

            assert embedder is not None
            assert embedder.device in ["mps", "cpu", "cuda"]

    def test_encode_text(self):
        """Test encoding text"""
        with (
            patch("src.embedders.clip_embedder._SKIP_EMBEDDERS", False),
            patch("src.embedders.clip_embedder.open_clip", create=True) as mock_open_clip,
            patch("src.embedders.clip_embedder.torch", create=True) as mock_torch,
        ):
            mock_torch.nn.functional.normalize.side_effect = lambda x, p=2, dim=-1: x
            mock_model = Mock()
            mock_tokenize = Mock(return_value=Mock(to=lambda device: Mock()))
            mock_model.encode_text.return_value = Mock(
                cpu=lambda: Mock(numpy=lambda: np.array([[0.1, 0.2, 0.3]]))
            )

            mock_open_clip.create_model_and_transforms.return_value = (mock_model, Mock(), Mock())

            embedder = CLIPEmbedder()
            embedder.tokenize = mock_tokenize
            embedder.model = mock_model

            result = embedder.encode_text(["test text"])

            assert isinstance(result, np.ndarray)


    def test_embed_segments_cached(self, tmp_path):
        """Test embedding segments with caching"""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"fake video")

        with (
            patch("src.embedders.clip_embedder._SKIP_EMBEDDERS", False),
            patch("src.embedders.clip_embedder.open_clip", create=True) as mock_open_clip,
            patch("src.embedders.clip_embedder.torch", create=True),
            patch("src.embedders.clip_embedder.av.open") as mock_av,
            patch("src.embedders.clip_embedder.load") as mock_load,
        ):
            mock_open_clip.create_model_and_transforms.return_value = (Mock(), Mock(), Mock())
            mock_load.return_value = ([{"t0": 0, "t1": 5, "emb": np.zeros(512)}], {})

            embedder = CLIPEmbedder()

            segments, meta = embedder.embed_segments(str(video))



            # Should return cached result
            assert len(segments) > 0


pytestmark = [pytest.mark.unit, pytest.mark.torch, pytest.mark.requires_torch]
