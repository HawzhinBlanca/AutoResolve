"""Tests for embedders/vjepa_embedder.py"""

from unittest.mock import MagicMock, Mock, PropertyMock, patch

import numpy as np
import pytest
import torch

# Mark as torch-dependent - will be skipped in CI
pytestmark = [pytest.mark.unit, pytest.mark.torch, pytest.mark.requires_torch]

from src.embedders.vjepa_embedder import (
    DividedSpaceTimeAttention,
    DropPath,
    Mlp,
    TimeSformerModel,
    VJEPAEmbedder,
)


class TestTimeSformerModel:
    """Test TimeSformerModel"""

    def test_model_initialization(self):
        """Test model initialization"""
        model = TimeSformerModel(
            img_size=224,
            patch_size=16,
            num_frames=8,
            embed_dim=384,  # Smaller for testing
            depth=2,  # Small depth
            num_heads=6,
        )

        assert model.img_size == 224
        assert model.patch_size == 16
        assert model.embed_dim == 384
        assert model.num_patches == 196  # (224/16)^2

    def test_model_forward_pass(self):
        """Test model forward pass shape"""
        model = TimeSformerModel(
            img_size=224, patch_size=16, num_frames=4, embed_dim=192, depth=1, num_heads=3
        )

        # Create dummy input: (batch, frames, channels, height, width)
        x = torch.randn(1, 4, 3, 224, 224)

        with torch.no_grad():
            output = model(x)

        # Output should be (batch, frames * patches + frames, embed_dim)
        assert output.shape[0] == 1
        assert output.shape[2] == 192


class TestDividedSpaceTimeAttention:
    """Test DividedSpaceTimeAttention"""

    def test_attention_initialization(self):
        """Test attention initialization"""
        attn = DividedSpaceTimeAttention(dim=384, num_heads=6, qkv_bias=True, num_frames=8)

        assert attn.dim == 384
        assert attn.num_heads == 6
        assert attn.num_frames == 8


class TestMlp:
    """Test MLP module"""

    def test_mlp_initialization(self):
        """Test MLP initialization"""
        mlp = Mlp(in_features=384, hidden_features=1536, drop=0.1)

        assert mlp is not None

    def test_mlp_forward(self):
        """Test MLP forward pass"""
        mlp = Mlp(in_features=384, hidden_features=1536, drop=0.0)

        x = torch.randn(2, 10, 384)

        with torch.no_grad():
            output = mlp(x)

        assert output.shape == x.shape


class TestDropPath:
    """Test DropPath"""

    def test_droppath_zero_prob(self):
        """Test DropPath with zero drop probability"""
        drop_path = DropPath(drop_prob=0.0)
        x = torch.randn(4, 10, 384)

        output = drop_path(x)
        assert torch.allclose(output, x)

    def test_droppath_eval_mode(self):
        """Test DropPath in eval mode"""
        drop_path = DropPath(drop_prob=0.5)
        drop_path.eval()
        x = torch.randn(4, 10, 384)

        output = drop_path(x)
        assert torch.allclose(output, x)


class TestVJEPAEmbedderInit:
    """Test VJEPAEmbedder initialization"""

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_initialization_basic(self, mock_mem, mock_seeds):
        """Test basic embedder initialization"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        assert embedder is not None
        assert hasattr(embedder, "device")
        assert hasattr(embedder, "model")

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.torch.cuda.is_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_device_selection_cuda(self, mock_cuda, mock_mem, mock_seeds):
        """Test CUDA device selection"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        assert embedder.device.type == "cuda"

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.torch.cuda.is_available", return_value=False)
    @patch("src.embedders.vjepa_embedder.torch.backends.mps.is_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_device_selection_mps(self, mock_mps, mock_cuda, mock_mem, mock_seeds):
        """Test MPS device selection"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        assert embedder.device.type == "mps"
        assert embedder.dtype == torch.float32  # MPS uses float32

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.torch.cuda.is_available", return_value=False)
    @patch("src.embedders.vjepa_embedder.torch.backends.mps.is_available", return_value=False)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_device_selection_cpu(self, mock_mps, mock_cuda, mock_mem, mock_seeds):
        """Test CPU device selection"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        assert embedder.device == torch.device("cpu")

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_model_size_base(self, mock_mem, mock_seeds):
        """Test base model size"""
        embedder = VJEPAEmbedder(model_size="base", use_real_vjepa2=False)

        assert embedder.embed_dim == 768

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_model_size_large(self, mock_mem, mock_seeds):
        """Test large model size"""
        embedder = VJEPAEmbedder(model_size="large", use_real_vjepa2=False)

        assert embedder.embed_dim == 1024

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=False)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_memory_constrained_fallback(self, mock_mem, mock_seeds):
        """Test fallback to base model when memory constrained"""
        embedder = VJEPAEmbedder(model_size="large", memory_safe_mode=True, use_real_vjepa2=False)

        # Should fall back to base model
        assert embedder.embed_dim == 768

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", True)
    @patch("src.embedders.vjepa_embedder.AutoModel")
    @patch("src.embedders.vjepa_embedder.VideoMAEImageProcessor")
    def test_vjepa2_loading(self, mock_processor, mock_model, mock_mem, mock_seeds):
        """Test V-JEPA-2 model loading"""
        # Mock successful model loading
        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        mock_processor_instance = MagicMock()
        mock_processor.from_pretrained.return_value = mock_processor_instance

        embedder = VJEPAEmbedder(use_real_vjepa2=True)

        assert embedder.use_real_vjepa2 is True
        assert embedder.embed_dim == 1024

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", True)
    @patch("src.embedders.vjepa_embedder.AutoModel")
    def test_vjepa2_fallback_on_error(self, mock_model, mock_mem, mock_seeds):
        """Test fallback to TimeSformer when V-JEPA-2 fails"""
        # Mock loading failure
        mock_model.from_pretrained.side_effect = Exception("Model not found")

        embedder = VJEPAEmbedder(use_real_vjepa2=True)

        # Should fall back
        assert embedder.use_real_vjepa2 is False
        assert hasattr(embedder, "model")


class TestVJEPAEmbedderCheckpoints:
    """Test checkpoint functionality"""

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    @patch("src.embedders.vjepa_embedder.torch.save")
    def test_save_checkpoint(self, mock_save, mock_mem, mock_seeds):
        """Test saving checkpoint"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        embedder.save_checkpoint("/tmp/checkpoint.pth")

        mock_save.assert_called_once()
        args = mock_save.call_args[0]
        assert "model_state_dict" in args[0]
        assert "config" in args[0]

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_load_checkpoint(self, mock_mem, mock_seeds):
        """Test loading checkpoint"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        # Create a dummy checkpoint
        dummy_checkpoint = {
            "model_state_dict": embedder.model.state_dict(),
            "model_tag": "timesformer-base",
            "weights_hash": "dummy_hash",
            "embed_dim": embedder.embed_dim,
            "timestamp": 0,
            "device": "cpu",
        }
        checkpoint_path = "/tmp/dummy_checkpoint.pth"
        torch.save(dummy_checkpoint, checkpoint_path)

        # Now, load the checkpoint
        assert embedder.load_checkpoint(checkpoint_path) is True

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_compute_weights_hash(self, mock_mem, mock_seeds):
        """Test weights hash computation"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        hash1 = embedder._compute_weights_hash()
        hash2 = embedder._compute_weights_hash()

        # Should be deterministic
        assert hash1 == hash2
        assert isinstance(hash1, str)
        assert len(hash1) == 64  # SHA256


import av


def create_dummy_video(path, duration=5, frame_rate=30, width=224, height=224):
    container = av.open(path, mode="w")
    stream = container.add_stream("mpeg4", rate=frame_rate)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"

    for frame_i in range(duration * frame_rate):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :, 1] = 255  # Green screen
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    # Flush stream
    for packet in stream.encode():
        container.mux(packet)

    # Close the file
    container.close()


class TestVJEPAEmbedderVideoProcessing:
    """Test video processing methods"""

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_read_video_frames(self, mock_mem, mock_seeds):
        """Test reading video frames"""

        video_path = "/tmp/test_video.mp4"
        create_dummy_video(video_path)

        embedder = VJEPAEmbedder(use_real_vjepa2=False)
        frames, _ = embedder._read_video_frames(video_path, fps=30, max_frames=16)

        assert len(frames) == 16
        assert frames[0].shape == (224, 224, 3)

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_preprocess_frames_timeformer(self, mock_mem, mock_seeds):
        """Test preprocessing frames for TimeSformer"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        # Create mock frames
        frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(16)]

        result = embedder._preprocess_frames(frames)

        assert isinstance(result, torch.Tensor)
        assert result.shape[0] == 16  # frames
        assert result.shape[1] == 16  # frames
        assert result.shape[2] == 3  # channels

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    def test_temporal_attention_pooling(self, mock_mem, mock_seeds):
        """Test temporal attention pooling"""
        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        # Create mock features: (batch, num_frames * num_patches, embed_dim)
        num_frames = 8
        num_patches = 196
        embed_dim = 768
        patch_features = torch.randn(1, num_frames, num_patches, embed_dim)

        print(patch_features.shape)
        result = embedder._temporal_attention_pooling(patch_features)

        # Should output (batch, embed_dim)
        assert result.shape == (1, embed_dim)


class TestVJEPAEmbedderEmbedding:
    """Test full embedding generation"""

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    @patch("src.utils.cache.load")
    def test_embed_segments_with_cache(self, mock_cache_load, mock_mem, mock_seeds):
        """Test embedding with cache hit"""
        video_path = "/tmp/test_video_cache.mp4"
        create_dummy_video(video_path)

        # Mock cache hit
        cached_result = {
            "segments": [
                {"t0": 0.0, "t1": 5.0, "emb": [0.1] * 768},
                {"t0": 5.0, "t1": 10.0, "emb": [0.2] * 768},
            ],
            "metadata": {"video_duration": 10.0, "fps": 1.0},
        }
        mock_cache_load.return_value = cached_result

        embedder = VJEPAEmbedder(use_real_vjepa2=False)
        segments, metadata = embedder.embed_segments(video_path)

        assert len(segments) == 2
        assert segments[0]["t0"] == 0.0
        mock_cache_load.assert_called_once()

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    @patch("src.utils.cache.load", return_value=(None, None))
    @patch("src.utils.cache.save")
    def test_embed_segments_cache_miss(
        self, mock_cache_save, mock_cache_load, mock_mem, mock_seeds
    ):
        """Test embedding generation without cache"""
        video_path = "/tmp/test_video_cache_miss.mp4"
        create_dummy_video(video_path)

        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        # Mock model forward pass
        with patch.object(embedder.model, "forward") as mock_forward:
            mock_output = torch.randn(1, 8, 197, 768)
            mock_forward.return_value = mock_output

            segments, metadata = embedder.embed_segments(video_path, window=5, fps=1.0)

        assert isinstance(segments, list)
        assert isinstance(metadata, dict)
        assert "video_duration" in metadata

    @patch("src.embedders.vjepa_embedder.set_seeds")
    @patch("src.embedders.vjepa_embedder.check_memory_available", return_value=True)
    @patch("src.embedders.vjepa_embedder.HAS_VJEPA2", False)
    @patch("src.embedders.vjepa_embedder.av")
    def test_embed_segments_invalid_video(self, mock_av, mock_mem, mock_seeds):
        """Test error handling for invalid video"""
        mock_av.open.side_effect = Exception("Cannot open video")

        embedder = VJEPAEmbedder(use_real_vjepa2=False)

        with pytest.raises(Exception):
            embedder.embed_segments("/invalid/video.mp4")


pytestmark = [pytest.mark.unit, pytest.mark.torch, pytest.mark.requires_torch]
