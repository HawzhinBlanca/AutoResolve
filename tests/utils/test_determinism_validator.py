"""Unit tests for src/utils/determinism_validator.py."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.utils.determinism_validator import DeterminismValidator


@pytest.fixture
def torch_stub(monkeypatch):
    class CudaStub:
        def __init__(self):
            self.manual_seed_calls = []
            self.manual_seed_all_calls = []
            self.available = True

        def is_available(self):
            return self.available

        def manual_seed(self, seed):
            self.manual_seed_calls.append(seed)

        def manual_seed_all(self, seed):
            self.manual_seed_all_calls.append(seed)

    class MpsStub:
        def __init__(self):
            self.manual_seed_calls = []
            self.available = False

        def is_available(self):
            return self.available

        def manual_seed(self, seed):
            self.manual_seed_calls.append(seed)

    class TorchStub:
        def __init__(self):
            self.manual_seed_calls = []
            self.cuda = CudaStub()
            self.backends = SimpleNamespace(
                cudnn=SimpleNamespace(deterministic=False, benchmark=True),
                mps=MpsStub(),
            )

        def manual_seed(self, seed):
            self.manual_seed_calls.append(seed)

    TensorStub = type("TensorStub", (), {})
    stub = TorchStub()
    stub.Tensor = TensorStub
    monkeypatch.setitem(sys.modules, "torch", stub)
    monkeypatch.setattr("src.utils.determinism_validator.torch", stub)
    return stub


def test_set_all_seeds_sets_environment(torch_stub):
    prev_hash_seed = os.environ.get("PYTHONHASHSEED")
    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    validator = DeterminismValidator(seed=7)
    validator.set_all_seeds()

    assert torch_stub.manual_seed_calls == [7]
    assert torch_stub.cuda.manual_seed_calls == [7]
    assert torch_stub.cuda.manual_seed_all_calls == [7]
    assert torch_stub.backends.cudnn.deterministic is True
    assert torch_stub.backends.cudnn.benchmark is False
    assert os.environ["PYTHONHASHSEED"] == "7"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"

    # Restore environment to avoid test cross-talk
    if prev_hash_seed is not None:
        os.environ["PYTHONHASHSEED"] = prev_hash_seed
    else:
        os.environ.pop("PYTHONHASHSEED", None)

    if prev_cublas is not None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def test_hash_object_handles_nested_structures(torch_stub):
    validator = DeterminismValidator()

    array = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    dict_hash = validator.hash_object({"b": 2, "a": 1})
    list_hash = validator.hash_object([array, {"k": "v"}])

    # Deterministic across invocations
    assert dict_hash == validator.hash_object({"a": 1, "b": 2})
    assert list_hash == validator.hash_object([array, {"k": "v"}])

    # Different objects yield different hashes
    assert dict_hash != validator.hash_object({"a": 1, "b": 3})
    assert list_hash != validator.hash_object([array + 1, {"k": "v"}])
