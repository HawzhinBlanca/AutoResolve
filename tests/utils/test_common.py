"""Robust unit tests for src/utils/common.py."""

import importlib
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pytest import MonkeyPatch

pytestmark = pytest.mark.unit


class FakeCudaBackend:
    """Minimal CUDA stub capturing seed calls."""

    def __init__(self):
        self.available = False
        self.manual_seed_calls = []
        self.manual_seed_all_calls = []

    def is_available(self) -> bool:
        return self.available

    def manual_seed(self, seed: int) -> None:
        self.manual_seed_calls.append(seed)

    def manual_seed_all(self, seed: int) -> None:
        self.manual_seed_all_calls.append(seed)

    def reset(self) -> None:
        self.manual_seed_calls.clear()
        self.manual_seed_all_calls.clear()


class FakeMpsBackend:
    """Minimal MPS stub capturing seed calls."""

    def __init__(self):
        self.available = False
        self.manual_seed_calls = []

    def is_available(self) -> bool:
        return self.available

    def manual_seed(self, seed: int) -> None:
        self.manual_seed_calls.append(seed)

    def reset(self) -> None:
        self.manual_seed_calls.clear()


class FakeTorch:
    """Torch shim that exposes CUDA and MPS availability."""

    def __init__(self):
        self.manual_seed_calls = []
        self.cuda = FakeCudaBackend()
        self.mps = FakeMpsBackend()
        self.backends = SimpleNamespace(mps=self.mps)

    def manual_seed(self, seed: int) -> None:
        self.manual_seed_calls.append(seed)

    def reset(self) -> None:
        self.manual_seed_calls.clear()
        self.cuda.reset()
        self.mps.reset()


@pytest.fixture(scope="session")
def common_module():
    """Reloads src.utils.common with a session-scoped fake torch backend."""
    patch = MonkeyPatch()
    fake_torch = FakeTorch()
    patch.setitem(sys.modules, "torch", fake_torch)

    module = importlib.import_module("src.utils.common")
    module = importlib.reload(module)

    yield module, fake_torch

    patch.undo()
    sys.modules.pop("src.utils.common", None)


@pytest.fixture
def common_env(common_module):
    """Resets RNG state and fake torch call tracking per test."""
    module, fake_torch = common_module
    fake_torch.reset()
    fake_torch.cuda.available = False
    fake_torch.mps.available = False
    np.random.seed(0)
    random.seed(0)
    return module, fake_torch


@pytest.mark.parametrize(
    ("vector_a", "vector_b", "expected"),
    [
        ([1.0, 0.0], [1.0, 0.0], 1.0),
        ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ([1.0, 1.0], [1.0, 0.0], pytest.approx(0.70710678)),
    ],
)
def test_cosine_similarity_expected_values(vector_a, vector_b, expected, common_env):
    module, _ = common_env
    assert module.VectorSimilarityCalculator.cosine_similarity(vector_a, vector_b) == expected
    assert module.cos(vector_a, vector_b) == expected
    assert module.cosine(vector_a, vector_b) == expected


def test_cosine_similarity_handles_dimension_mismatch(common_env):
    module, _ = common_env
    assert module.VectorSimilarityCalculator.cosine_similarity([1, 0], [1, 0, 0]) == 0.0


def test_cosine_similarity_returns_zero_for_near_zero_norm(common_env):
    module, _ = common_env
    nearly_zero = np.array([1e-12, 0.0])
    assert module.VectorSimilarityCalculator.cosine_similarity([1.0, 0.0], nearly_zero) == 0.0


@pytest.mark.parametrize(
    ("interval_a", "interval_b", "expected"),
    [
        ((0.0, 10.0), (5.0, 15.0), pytest.approx(5.0 / 15.0)),
        ((0.0, 6.0), (2.0, 4.0), pytest.approx(2.0 / 6.0)),
        ((0.0, 5.0), (5.0, 10.0), 0.0),
        ((2.0, 2.0), (3.0, 7.0), 0.0),
    ],
)
def test_interval_iou_cases(interval_a, interval_b, expected, common_env):
    module, _ = common_env
    assert module.IntervalOperations.intersection_over_union(interval_a, interval_b) == expected
    assert module.iou(interval_a, interval_b) == expected


def test_set_global_seed_seeds_all_backends(common_env):
    module, fake_torch = common_env
    fake_torch.cuda.available = True
    fake_torch.mps.available = True

    module.ReproducibilityManager.set_global_seed(321)
    first_numpy = np.random.rand()
    first_python = random.random()

    assert fake_torch.manual_seed_calls == [321]
    assert fake_torch.cuda.manual_seed_calls == [321]
    assert fake_torch.cuda.manual_seed_all_calls == [321]
    assert fake_torch.backends.mps.manual_seed_calls == [321]
    assert fake_torch.mps.manual_seed_calls == [321]

    module.ReproducibilityManager.set_global_seed(321)
    assert np.random.rand() == pytest.approx(first_numpy)
    assert random.random() == pytest.approx(first_python)


def test_set_global_seed_skips_unavailable_backends(common_env):
    module, fake_torch = common_env
    module.set_global_seed(77)

    assert fake_torch.manual_seed_calls == [77]
    assert fake_torch.cuda.manual_seed_calls == []
    assert fake_torch.cuda.manual_seed_all_calls == []
    assert fake_torch.backends.mps.manual_seed_calls == []
    assert fake_torch.mps.manual_seed_calls == []


def test_set_global_seed_changes_random_streams(common_env):
    module, fake_torch = common_env
    module.set_global_seed(101)
    seq_one = (np.random.rand(), random.random())

    module.set_global_seed(202)
    seq_two = (np.random.rand(), random.random())

    assert seq_one != seq_two
    assert fake_torch.manual_seed_calls == [101, 202]
