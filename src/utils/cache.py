"""
Embedding cache layer for AutoResolve.

Provides hash-based caching of expensive embeddings with
automatic serialization/deserialization.

Design Patterns:
- Repository Pattern for cache storage
- Builder Pattern for cache key construction
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Constants
CACHE_FILE_EXTENSION_NPZ = ".npz"
CACHE_FILE_EXTENSION_JSON = ".json"
CACHE_NPZ_ARRAY_KEY = "data"
DEFAULT_CACHE_DIR = "artifacts/cache"


class CacheKeyBuilder:
    """
    Builder pattern for constructing deterministic cache keys.

    Ensures consistent cache hits by creating reproducible hash keys
    from video parameters.
    """

    def __init__(self):
        self._components: List[str] = []

    def add_video_path(self, video_path: str) -> "CacheKeyBuilder":
        """Add video file path to cache key."""
        self._components.append(str(video_path))
        return self

    def add_frames_per_second(self, fps: float) -> "CacheKeyBuilder":
        """Add frames per second parameter."""
        self._components.append(str(fps))
        return self

    def add_window_size(self, window_size: int) -> "CacheKeyBuilder":
        """Add temporal window size."""
        self._components.append(str(window_size))
        return self

    def add_crop_params(self, crop: Any) -> "CacheKeyBuilder":
        """Add crop/resize parameters."""
        self._components.append(str(crop))
        return self

    def add_strategy(self, strategy: str) -> "CacheKeyBuilder":
        """Add processing strategy."""
        self._components.append(str(strategy))
        return self

    def add_model_tag(self, model_tag: str) -> "CacheKeyBuilder":
        """Add model identifier tag."""
        self._components.append(str(model_tag))
        return self

    def add_weights_hash(self, weights_hash: str) -> "CacheKeyBuilder":
        """Add model weights hash for versioning."""
        self._components.append(str(weights_hash))
        return self

    def build(self) -> str:
        """
        Build deterministic hash from all components.

        Returns:
            SHA-256 hexadecimal digest string
        """
        combined_key = "|".join(self._components)
        return hashlib.sha256(combined_key.encode()).hexdigest()


class EmbeddingCacheRepository:
    """
    Repository for persistent embedding storage.

    Manages serialization/deserialization of numpy arrays and
    metadata to disk using compressed NPZ format.
    """

    def __init__(self, cache_directory: str = DEFAULT_CACHE_DIR):
        """
        Initialize cache repository.

        Args:
            cache_directory: Directory for cache files
        """
        self.cache_dir = Path(cache_directory)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        cache_key: str,
        segments: np.ndarray,
        metadata: Dict[str, Any],
    ) -> None:
        """
        Save embeddings and metadata to cache.

        Args:
            cache_key: Unique cache identifier
            segments: Numpy array of embeddings
            metadata: Associated metadata dictionary

        Side Effects:
            - Creates .npz file for array data
            - Creates .json file for metadata
        """
        # Save compressed numpy array
        npz_path = self._get_npz_path(cache_key)
        np.savez_compressed(npz_path, **{CACHE_NPZ_ARRAY_KEY: segments})

        # Save metadata as JSON
        json_path = self._get_json_path(cache_key)
        with open(json_path, "w") as json_file:
            json.dump(metadata, json_file, indent=2)

    def load(
        self,
        cache_key: str,
    ) -> Optional[tuple[Any, Dict[str, Any]]]:
        """
        Load embeddings and metadata from cache.

        Args:
            cache_key: Unique cache identifier

        Returns:
            Tuple of (segments_list, metadata_dict) or None if not found
        """
        npz_path = self._get_npz_path(cache_key)
        json_path = self._get_json_path(cache_key)

        # Check if both files exist
        if not (npz_path.exists() and json_path.exists()):
            return None

        # Load numpy array
        npz_data = np.load(npz_path, allow_pickle=True)
        segments_array = npz_data[CACHE_NPZ_ARRAY_KEY]

        # Load metadata
        with open(json_path, "r") as json_file:
            metadata = json.load(json_file)

        # Convert to list for API compatibility
        segments_list = segments_array.tolist()

        return segments_list, metadata

    def exists(self, cache_key: str) -> bool:
        """Check if cache entry exists."""
        return self._get_npz_path(cache_key).exists() and self._get_json_path(cache_key).exists()

    def _get_npz_path(self, cache_key: str) -> Path:
        """Get full path for NPZ cache file."""
        return self.cache_dir / f"{cache_key}{CACHE_FILE_EXTENSION_NPZ}"

    def _get_json_path(self, cache_key: str) -> Path:
        """Get full path for JSON metadata file."""
        return self.cache_dir / f"{cache_key}{CACHE_FILE_EXTENSION_JSON}"


# Module-level repository instance (singleton pattern)
_default_repository: Optional[EmbeddingCacheRepository] = None


def _get_default_repository() -> EmbeddingCacheRepository:
    """Get or create default cache repository singleton."""
    global _default_repository
    if _default_repository is None:
        _default_repository = EmbeddingCacheRepository()
    return _default_repository


# Backward compatibility functions
def sha256_str(text: str) -> str:
    """
    Compute SHA-256 hash of string.

    Args:
        text: Input string

    Returns:
        Hexadecimal digest
    """
    return hashlib.sha256(text.encode()).hexdigest()


def key(
    video_path: str,
    fps: float,
    window: int,
    crop: Any,
    strategy: str,
    model_tag: str,
    weights_hash: str,
) -> str:
    """
    Generate cache key (backward compatibility wrapper).

    Use CacheKeyBuilder for new code.

    Args:
        video_path: Path to video file
        fps: Frames per second
        window: Temporal window size
        crop: Crop/resize parameters
        strategy: Processing strategy
        model_tag: Model identifier
        weights_hash: Model weights hash

    Returns:
        SHA-256 cache key
    """
    return (
        CacheKeyBuilder()
        .add_video_path(video_path)
        .add_frames_per_second(fps)
        .add_window_size(window)
        .add_crop_params(crop)
        .add_strategy(strategy)
        .add_model_tag(model_tag)
        .add_weights_hash(weights_hash)
        .build()
    )


def save(
    cache_dir: str,
    cache_key: str,
    segments: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """
    Save to cache (backward compatibility wrapper).

    Use EmbeddingCacheRepository.save() for new code.
    """
    repository = EmbeddingCacheRepository(cache_dir)
    repository.save(cache_key, segments, metadata)


def load(
    cache_dir: str,
    cache_key: str,
) -> tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Load from cache (backward compatibility wrapper).

    Use EmbeddingCacheRepository.load() for new code.

    Returns:
        Tuple of (segments_list, metadata_dict) or (None, None)
    """
    repository = EmbeddingCacheRepository(cache_dir)
    result = repository.load(cache_key)

    if result is None:
        return None, None

    return result
