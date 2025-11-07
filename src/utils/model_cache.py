"""
Model Cache - AutoResolve V5.0
Singleton cache for heavy ML models

FEATURES:
- Lazy loading (models loaded on first use)
- Memory-efficient (models loaded once, reused)
- Thread-safe singleton pattern
- Graceful cleanup
"""

import logging
import os
import threading
from typing import Optional

_SKIP_EMBEDDERS = os.getenv("AUTORESOLVE_SKIP_EMBEDDERS", "0").lower() in {"1", "true", "yes"}

if not _SKIP_EMBEDDERS:  # pragma: no cover - heavy deps may be unavailable in tests
    try:
        from src.embedders.vjepa_embedder import VJEPAEmbedder  # type: ignore
    except Exception:  # pylint: disable=broad-except
        VJEPAEmbedder = None  # type: ignore
    try:
        from src.embedders.clip_embedder import CLIPEmbedder  # type: ignore
    except Exception:  # pylint: disable=broad-except
        CLIPEmbedder = None  # type: ignore
else:
    VJEPAEmbedder = None  # type: ignore
    CLIPEmbedder = None  # type: ignore

logger = logging.getLogger(__name__)


class EmbedderCache:
    """
    Singleton cache for embedder models

    PERFORMANCE FIX:
    - Models loaded once and reused
    - Saves 5-10 seconds per request
    - Prevents memory thrashing
    """

    _instance: Optional["EmbedderCache"] = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton pattern with thread safety"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        """Initialize cache (only runs once)"""
        if self._initialized:
            return

        self._vjepa: Optional["VJEPAEmbedder"] = None
        self._clip: Optional["CLIPEmbedder"] = None
        self._vjepa_lock = threading.Lock()
        self._clip_lock = threading.Lock()
        self._initialized = True

        logger.info("✓ EmbedderCache singleton created")

    def get_vjepa(self) -> "VJEPAEmbedder":
        """
        Get V-JEPA embedder (lazy loaded, cached)

        Returns:
            Cached V-JEPA embedder instance
        """
        if self._vjepa is None:
            with self._vjepa_lock:
                # Double-check locking pattern
                if self._vjepa is None:
                    logger.info("Loading V-JEPA model (one-time initialization)...")
                    embedder_cls = VJEPAEmbedder
                    if embedder_cls is None:
                        raise RuntimeError(
                            "VJEPAEmbedder not available. Install model dependencies or patch the cache during tests."
                        )

                    self._vjepa = embedder_cls(use_real_vjepa2=True, memory_safe_mode=True)
                    logger.info("✓ V-JEPA model loaded and cached")

        return self._vjepa

    def get_clip(self) -> "CLIPEmbedder":
        """
        Get CLIP embedder (lazy loaded, cached)

        Returns:
            Cached CLIP embedder instance
        """
        if self._clip is None:
            with self._clip_lock:
                # Double-check locking pattern
                if self._clip is None:
                    logger.info("Loading CLIP model (one-time initialization)...")
                    embedder_cls = CLIPEmbedder
                    if embedder_cls is None:
                        raise RuntimeError(
                            "CLIPEmbedder not available. Install model dependencies or patch the cache during tests."
                        )

                    self._clip = embedder_cls()
                    logger.info("✓ CLIP model loaded and cached")

        return self._clip

    def warmup(self):
        """
        Warmup cache by loading all models

        Call this at application startup to preload models
        """
        logger.info("Warming up embedder cache...")
        self.get_vjepa()
        self.get_clip()
        logger.info("✓ All models preloaded")

    def clear(self):
        """
        Clear cache and release memory

        WARNING: Next access will reload models (slow)
        """
        with self._vjepa_lock:
            if self._vjepa is not None:
                logger.info("Clearing V-JEPA from cache...")
                self._vjepa = None

        with self._clip_lock:
            if self._clip is not None:
                logger.info("Clearing CLIP from cache...")
                self._clip = None

        logger.info("✓ Embedder cache cleared")

    def get_stats(self) -> dict:
        """Get cache statistics"""
        return {
            "vjepa_loaded": self._vjepa is not None,
            "clip_loaded": self._clip is not None,
            "total_models_loaded": sum([self._vjepa is not None, self._clip is not None]),
        }


def get_embedder_cache() -> EmbedderCache:
    """
    Get embedder cache singleton

    Returns:
        Global EmbedderCache instance
    """
    return EmbedderCache()
