"""Tests for utils/cache.py - comprehensive edge cases"""

import json
import os
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import pytest

from src.utils.cache import (
    CACHE_NPZ_ARRAY_KEY,
    CacheKeyBuilder,
    EmbeddingCacheRepository,
    key,
    load,
    save,
    sha256_str,
)


class TestSha256Str:
    """Test sha256_str function"""

    def test_sha256_str_basic(self):
        """Test basic hash generation"""
        result = sha256_str("test_string")

        assert isinstance(result, str)
        assert len(result) == 64  # SHA256 hex length

    def test_sha256_str_deterministic(self):
        """Test hash is deterministic"""
        result1 = sha256_str("test")
        result2 = sha256_str("test")

        assert result1 == result2

    def test_sha256_str_empty_string(self):
        """Test empty string hash"""
        result = sha256_str("")

        assert isinstance(result, str)
        assert len(result) == 64

    def test_sha256_str_unicode(self):
        """Test unicode string hashing"""
        result = sha256_str("测试 🎬")

        assert isinstance(result, str)
        assert len(result) == 64

    def test_sha256_str_special_chars(self):
        """Test special characters"""
        result = sha256_str("test|string|with|pipes")

        assert isinstance(result, str)
        assert result != sha256_str("test")


class TestKey:
    """Test key generation"""

    def test_key_generation(self):
        """Test key generation with all params"""
        k = key("/path/to/video.mp4", 1.0, 16, 224, "temp_attn", "vjepa-base", "abc123")

        assert isinstance(k, str)
        assert len(k) == 64

    def test_key_deterministic(self):
        """Test key is deterministic"""
        k1 = key("/path/video.mp4", 1.0, 16, 224, "temp_attn", "vjepa", "hash1")
        k2 = key("/path/video.mp4", 1.0, 16, 224, "temp_attn", "vjepa", "hash1")

        assert k1 == k2

    def test_key_different_params_different_keys(self):
        """Test different params produce different keys"""
        k1 = key("/path/video.mp4", 1.0, 16, 224, "temp_attn", "vjepa", "hash1")
        k2 = key("/path/video.mp4", 2.0, 16, 224, "temp_attn", "vjepa", "hash1")

        assert k1 != k2

    def test_key_with_none(self):
        """Test key with None values"""
        k = key("/path/video.mp4", None, 16, 224, None, "vjepa", None)

        assert isinstance(k, str)
        assert len(k) == 64


def test_cache_key_builder_round_trip():
    builder = (
        CacheKeyBuilder()
        .add_video_path("/video.mp4")
        .add_frames_per_second(24.0)
        .add_window_size(32)
        .add_crop_params({"x": 0, "y": 0, "w": 1280, "h": 720})
        .add_strategy("heuristic")
        .add_model_tag("model-v1")
        .add_weights_hash("deadbeef")
    )

    manual_key = builder.build()
    helper_key = key(
        "/video.mp4",
        24.0,
        32,
        {"x": 0, "y": 0, "w": 1280, "h": 720},
        "heuristic",
        "model-v1",
        "deadbeef",
    )

    assert manual_key == helper_key


class TestSave:
    """Test save function"""

    def test_save_creates_directory(self, tmp_path):
        """Test save creates cache directory"""
        cache_dir = tmp_path / "cache"
        segments = [{"emb": [0.1, 0.2]}]
        meta = {"model": "test"}

        save(str(cache_dir), "test_key", segments, meta)

        assert cache_dir.exists()

    def test_save_creates_files(self, tmp_path):
        """Test save creates npz and json files"""
        cache_dir = tmp_path / "cache"
        segments = [{"emb": np.array([0.1, 0.2])}]
        meta = {"model": "test"}

        save(str(cache_dir), "test_key", segments, meta)

        npz_file = cache_dir / "test_key.npz"
        json_file = cache_dir / "test_key.json"

        assert npz_file.exists()
        assert json_file.exists()

    def test_save_large_data(self, tmp_path):
        """Test saving large data structures"""
        cache_dir = tmp_path / "cache"
        segments = [{"emb": np.random.rand(768)} for _ in range(1000)]
        meta = {"segments": len(segments)}

        save(str(cache_dir), "large_key", segments, meta)

        assert (cache_dir / "large_key.npz").exists()
        assert (cache_dir / "large_key.json").exists()

    def test_save_nested_metadata(self, tmp_path):
        """Test saving nested metadata"""
        cache_dir = tmp_path / "cache"
        segments = []
        meta = {"model": "vjepa", "config": {"fps": 1.0, "window": 16, "nested": {"deep": "value"}}}

        save(str(cache_dir), "nested_key", segments, meta)

        json_file = cache_dir / "nested_key.json"
        with open(json_file) as handle:
            loaded_meta = json.load(handle)

        assert loaded_meta["config"]["nested"]["deep"] == "value"

    def test_save_with_existing_directory(self, tmp_path):
        """Test save works with existing directory"""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        segments = []
        meta = {"test": "data"}

        save(str(cache_dir), "existing_key", segments, meta)

        assert (cache_dir / "existing_key.npz").exists()


class TestLoad:
    """Test load function"""

    def test_load_missing_files(self, tmp_path):
        """Test load returns None for missing cache"""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        segments, meta = load(str(cache_dir), "nonexistent_key")

        assert segments is None
        assert meta is None

    def test_load_existing_cache(self, tmp_path):
        """Test loading existing cache"""
        cache_dir = tmp_path / "cache"
        segments = [{"emb": np.array([0.1, 0.2])}]
        meta = {"model": "test"}

        save(str(cache_dir), "test_key", segments, meta)

        loaded_segments, loaded_meta = load(str(cache_dir), "test_key")

        assert loaded_segments is not None
        assert loaded_meta is not None
        assert loaded_meta["model"] == "test"

    def test_load_partial_cache_missing_npz(self, tmp_path):
        """Test load handles missing npz file"""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # Create only JSON file
        json_file = cache_dir / "partial_key.json"
        json_file.write_text(json.dumps({"model": "test"}))

        segments, meta = load(str(cache_dir), "partial_key")

        assert segments is None
        assert meta is None

    def test_load_partial_cache_missing_json(self, tmp_path):
        """Test load handles missing json file"""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # Create only NPZ file
        npz_file = cache_dir / "partial_key.npz"
        np.savez_compressed(npz_file, data=[])

        segments, meta = load(str(cache_dir), "partial_key")

        assert segments is None
        assert meta is None

    def test_load_corrupted_json(self, tmp_path):
        """Test load handles corrupted JSON"""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # Create corrupted JSON
        json_file = cache_dir / "corrupt_key.json"
        json_file.write_text("{invalid json}")

        npz_file = cache_dir / "corrupt_key.npz"
        np.savez_compressed(npz_file, data=[])

        with pytest.raises((json.JSONDecodeError, ValueError)):
            load(str(cache_dir), "corrupt_key")

    def test_load_empty_segments(self, tmp_path):
        """Test loading empty segments"""
        cache_dir = tmp_path / "cache"
        segments = []
        meta = {"model": "test"}

        save(str(cache_dir), "empty_key", segments, meta)

        loaded_segments, loaded_meta = load(str(cache_dir), "empty_key")

        assert loaded_segments == []
        assert loaded_meta["model"] == "test"


def test_embedding_repository_exists_requires_metadata(tmp_path):
    cache_dir = tmp_path / "cache"
    repo = EmbeddingCacheRepository(str(cache_dir))

    repo.save("entry", np.array([[1, 2, 3]]), {"foo": "bar"})
    assert repo.exists("entry") is True

    repo._get_json_path("entry").unlink()
    assert repo.exists("entry") is False

    def test_load_complex_numpy_arrays(self, tmp_path):
        """Test loading complex numpy arrays"""
        cache_dir = tmp_path / "cache"
        segments = [
            {"emb": np.random.rand(768), "t0": 0.0, "t1": 5.0},
            {"emb": np.random.rand(768), "t0": 5.0, "t1": 10.0},
        ]
        meta = {"segments": 2}

        save(str(cache_dir), "complex_key", segments, meta)

        loaded_segments, loaded_meta = load(str(cache_dir), "complex_key")

        assert len(loaded_segments) == 2
        assert "emb" in loaded_segments[0]


class TestCacheEdgeCases:
    """Test edge cases and error conditions"""

    def test_save_with_permission_error(self, tmp_path):
        """Test save handles permission errors"""
        cache_dir = tmp_path / "readonly_cache"
        cache_dir.mkdir()
        cache_dir.chmod(0o444)  # Read-only

        try:
            segments = []
            meta = {"test": "data"}

            with pytest.raises((PermissionError, OSError)):
                save(str(cache_dir), "test_key", segments, meta)
        finally:
            cache_dir.chmod(0o755)

    def test_key_with_very_long_path(self):
        """Test key generation with very long path"""
        long_path = "/" + "a" * 1000 + "/video.mp4"

        k = key(long_path, 1.0, 16, 224, "temp_attn", "vjepa", "hash")

        assert isinstance(k, str)
        assert len(k) == 64

    def test_save_with_unicode_in_metadata(self, tmp_path):
        """Test saving metadata with unicode"""
        cache_dir = tmp_path / "cache"
        segments = []
        meta = {"title": "测试视频 🎬", "model": "vjepa"}

        save(str(cache_dir), "unicode_key", segments, meta)

        loaded_segments, loaded_meta = load(str(cache_dir), "unicode_key")

        assert loaded_meta["title"] == "测试视频 🎬"


class TestCacheKeyBuilder:
    """Direct tests for CacheKeyBuilder semantics."""

    def test_builder_produces_stable_hash(self):
        builder = CacheKeyBuilder()
        key1 = (
            builder.add_video_path("/video.mp4")
            .add_frames_per_second(23.976)
            .add_window_size(16)
            .add_strategy("temporal")
            .add_model_tag("vjepa")
            .add_weights_hash("abc123")
            .build()
        )

        key2 = (
            CacheKeyBuilder()
            .add_video_path("/video.mp4")
            .add_frames_per_second(23.976)
            .add_window_size(16)
            .add_strategy("temporal")
            .add_model_tag("vjepa")
            .add_weights_hash("abc123")
            .build()
        )

        assert key1 == key2
        assert len(key1) == 64

    def test_builder_handles_optional_components(self):
        key1 = CacheKeyBuilder().add_video_path("clip.mov").build()
        key2 = CacheKeyBuilder().add_video_path("clip.mov").add_crop_params(None).build()

        assert key1 != key2  # Explicit None still influences hash material


class TestEmbeddingCacheRepository:
    """Validate repository persistence behaviour."""

    def test_repository_roundtrip(self, tmp_path):
        repo = EmbeddingCacheRepository(cache_directory=str(tmp_path))
        segments = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        metadata = {"version": 1, "notes": "sample"}

        repo.save("test_key", segments, metadata)

        assert repo.exists("test_key") is True
        loaded_segments, loaded_metadata = repo.load("test_key")
        assert loaded_segments == segments.tolist()
        assert loaded_metadata == metadata

        npz_path = tmp_path / "test_key.npz"
        with np.load(npz_path, allow_pickle=True) as npz_file:
            assert CACHE_NPZ_ARRAY_KEY in npz_file

    def test_repository_missing_entry(self, tmp_path):
        repo = EmbeddingCacheRepository(cache_directory=str(tmp_path))
        assert repo.load("missing_key") is None


pytestmark = pytest.mark.unit
