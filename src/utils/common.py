"""
Common utilities for vector operations and reproducibility.

This module provides numerical utilities with robust error handling,
type safety, and performance optimization.
"""

import logging
import random
from typing import Tuple, Union

import numpy as np
import torch

# Type aliases for clarity
Vector = Union[np.ndarray, list]
Interval = Tuple[float, float]

# Constants - extracted magic numbers
EPSILON_ZERO_VECTOR = 1e-10
COSINE_SIMILARITY_MIN = -1.0
COSINE_SIMILARITY_MAX = 1.0
DEFAULT_RANDOM_SEED = 1234

logger = logging.getLogger(__name__)


class VectorSimilarityCalculator:
    """
    Strategy pattern for computing vector similarities.

    Encapsulates similarity metrics with proper error handling
    and numerical stability.
    """

    @staticmethod
    def cosine_similarity(
        vector_a: Vector,
        vector_b: Vector,
    ) -> float:
        """
        Compute cosine similarity between two vectors with robust error handling.

        Args:
            vector_a: First vector (numpy array or list)
            vector_b: Second vector (numpy array or list)

        Returns:
            Cosine similarity in range [-1.0, 1.0]
            Returns 0.0 for zero vectors or dimension mismatches

        Performance: O(n) where n is vector dimension
        """
        # Early return for dimension mismatch
        if not VectorSimilarityCalculator._have_matching_dimensions(vector_a, vector_b):
            logger.debug(
                f"Cosine similarity dimension mismatch: "
                f"{np.shape(vector_a)} vs {np.shape(vector_b)}"
            )
            return 0.0

        # Compute vector norms
        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)

        # Handle zero vectors (numerical stability)
        if norm_a < EPSILON_ZERO_VECTOR or norm_b < EPSILON_ZERO_VECTOR:
            return 0.0

        # Compute dot product and normalize
        dot_product = np.dot(vector_a, vector_b)
        similarity = dot_product / (norm_a * norm_b)

        # Clip to valid range (handle numerical errors)
        return float(np.clip(similarity, COSINE_SIMILARITY_MIN, COSINE_SIMILARITY_MAX))

    @staticmethod
    def _have_matching_dimensions(
        vector_a: Vector,
        vector_b: Vector,
    ) -> bool:
        """Check if two vectors have compatible dimensions."""
        return np.shape(vector_a) == np.shape(vector_b)


class IntervalOperations:
    """
    Utility class for interval/range operations.

    Provides intersection-over-union (IoU) and other interval metrics
    commonly used in video analysis.
    """

    @staticmethod
    def intersection_over_union(
        interval_a: Interval,
        interval_b: Interval,
    ) -> float:
        """
        Calculate Intersection over Union (IoU) for two time intervals.

        Args:
            interval_a: First interval as (start, end) tuple
            interval_b: Second interval as (start, end) tuple

        Returns:
            IoU score in range [0.0, 1.0]

        Performance: O(1) - constant time operation
        """
        start_a, end_a = interval_a
        start_b, end_b = interval_b

        # Calculate intersection
        intersection_start = max(start_a, start_b)
        intersection_end = min(end_a, end_b)

        # No overlap case
        if intersection_end <= intersection_start:
            return 0.0

        # Calculate areas
        intersection_duration = intersection_end - intersection_start
        union_duration = (end_a - start_a) + (end_b - start_b) - intersection_duration

        # Avoid division by zero
        if union_duration <= 0:
            return 0.0

        return intersection_duration / union_duration


class ReproducibilityManager:
    """
    Manages random seeds for reproducible experiments.

    Ensures deterministic behavior across NumPy, Python random,
    and PyTorch backends (CPU, CUDA, MPS).
    """

    @staticmethod
    def set_global_seed(seed: int = DEFAULT_RANDOM_SEED) -> None:
        """
        Set all random number generator seeds for reproducibility.

        Args:
            seed: Random seed value (default: 1234)

        Side Effects:
            - Sets NumPy random seed
            - Sets Python random seed
            - Sets PyTorch CPU seed
            - Sets PyTorch CUDA seed (if available)
            - Sets PyTorch MPS seed (if available on Apple Silicon)
        """
        # NumPy RNG
        np.random.seed(seed)

        # Python standard library RNG
        random.seed(seed)

        # PyTorch CPU RNG
        torch.manual_seed(seed)

        # PyTorch CUDA RNG (NVIDIA GPUs)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # PyTorch MPS RNG (Apple Silicon)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

        logger.info(f"Set global random seed to {seed} for reproducibility")


# Backward compatibility aliases
def cos(vector_a: Vector, vector_b: Vector) -> float:
    """
    Cosine similarity (backward compatibility wrapper).

    Use VectorSimilarityCalculator.cosine_similarity() for new code.
    """
    return VectorSimilarityCalculator.cosine_similarity(vector_a, vector_b)


def cosine(vector_a: Vector, vector_b: Vector) -> float:
    """Alias for cosine similarity (broll_scoring compatibility)."""
    return VectorSimilarityCalculator.cosine_similarity(vector_a, vector_b)


def iou(interval_a: Interval, interval_b: Interval) -> float:
    """
    Intersection over Union (backward compatibility wrapper).

    Use IntervalOperations.intersection_over_union() for new code.
    """
    return IntervalOperations.intersection_over_union(interval_a, interval_b)


def set_global_seed(seed: int = DEFAULT_RANDOM_SEED) -> None:
    """
    Set random seeds (backward compatibility wrapper).

    Use ReproducibilityManager.set_global_seed() for new code.
    """
    ReproducibilityManager.set_global_seed(seed)
