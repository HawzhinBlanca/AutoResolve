"""Unit tests for src/utils/memory.py helpers."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.utils.memory as memory


@pytest.fixture
def torch_stub(monkeypatch):
    """Inject a lightweight torch stub to capture seed and cache calls."""

    class CudaStub:
        def __init__(self):
            self.available = True
            self.manual_seed_calls = []
            self.manual_seed_all_calls = []
            self.empty_cache_called = 0
            self.synchronize_called = 0

        def is_available(self):
            return self.available

        def manual_seed(self, seed):
            self.manual_seed_calls.append(seed)

        def manual_seed_all(self, seed):
            self.manual_seed_all_calls.append(seed)

        def empty_cache(self):
            self.empty_cache_called += 1

        def synchronize(self):
            self.synchronize_called += 1

    class MpsStub:
        @staticmethod
        def is_available():
            return False

    class TorchStub:
        def __init__(self):
            self.cuda = CudaStub()
            self.manual_seed_calls = []
            self.backends = SimpleNamespace(
                cudnn=SimpleNamespace(deterministic=False, benchmark=True),
                mps=MpsStub(),
            )

        def manual_seed(self, seed):
            self.manual_seed_calls.append(seed)

    stub = TorchStub()
    monkeypatch.setattr(memory, "torch", stub)
    yield stub
    monkeypatch.setattr(memory, "torch", None)


@pytest.fixture
def psutil_stub(monkeypatch):
    """Provide deterministic psutil responses."""

    class MemoryInfo:
        def __init__(self, rss, vms):
            self.rss = rss
            self.vms = vms

    class ProcessStub:
        def __init__(self):
            self._info = MemoryInfo(rss=2 * 1024**3, vms=3 * 1024**3)

        def memory_info(self):
            return self._info

        def cpu_percent(self, interval=0.1):
            return 17.5

    class VirtualMemory:
        def __init__(self):
            self.available = 10 * 1024**3
            self.percent = 42.0
            self.total = 16 * 1024**3
            self.used = 6 * 1024**3

    class ProcIterEntry:
        def __init__(self, name):
            self.info = {"name": name, "memory_info": MemoryInfo(rss=256 * 1024**2, vms=0)}

    class PsutilStub:
        def Process(self, *args, **kwargs):
            return ProcessStub()

        def virtual_memory(self):
            return VirtualMemory()

        def process_iter(self, attrs):
            return iter([ProcIterEntry("AutoResolveUI"), ProcIterEntry("OtherProcess")])

    stub = PsutilStub()
    monkeypatch.setattr(memory, "psutil", stub)
    return stub


def test_set_seeds_sets_numpy_and_random(torch_stub):
    memory.set_seeds(42)
    first = np.random.rand()
    rnd_first = np.random.rand()

    memory.set_seeds(42)
    second = np.random.rand()
    rnd_second = np.random.rand()

    assert first == pytest.approx(second)
    assert rnd_first == pytest.approx(rnd_second)
    assert torch_stub.manual_seed_calls[0] == 42
    assert torch_stub.cuda.manual_seed_calls[0] == 42
    assert torch_stub.cuda.manual_seed_all_calls[0] == 42
    assert torch_stub.backends.cudnn.deterministic is True
    assert torch_stub.backends.cudnn.benchmark is False


def test_enforce_budget_triggers_degradation(torch_stub, monkeypatch):
    sequence = [18.0, 18.0, 18.0, 12.0]  # GB reported by rss_gb

    def fake_rss():
        return sequence.pop(0) if sequence else 12.0

    monkeypatch.setattr(memory, "rss_gb", fake_rss)

    budget = memory.Budget(max_gb=16.0, fps=4.0, window=32, crop=512)
    changes, updated = memory.enforce_budget(budget, device="cuda", aggressive=True)

    assert ("fps", pytest.approx(0.5)) in changes or ("fps", 0.5) in changes
    assert any(change[0] in {"window", "crop"} for change in changes)
    assert updated.fps <= 2.0
    assert torch_stub.cuda.empty_cache_called >= 1
    assert torch_stub.cuda.synchronize_called >= 1


def test_check_memory_available_warns(monkeypatch, psutil_stub):
    monkeypatch.setattr(
        psutil_stub,
        "virtual_memory",
        lambda: SimpleNamespace(
            available=1 * 1024**3, percent=90.0, total=16 * 1024**3, used=15 * 1024**3
        ),
    )

    with pytest.warns(UserWarning):
        assert memory.check_memory_available(required_gb=4.0) is False


def test_emit_metrics_appends_jsonl(tmp_path):
    path = tmp_path / "metrics" / "log.jsonl"
    memory.emit_metrics("unit_test", {"value": 1}, path=str(path))
    memory.emit_metrics("unit_test", {"value": 2}, path=str(path))

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    payload = json.loads(lines[0])
    assert payload["name"] == "unit_test"
    assert "ts" in payload


def test_collect_system_metrics(psutil_stub):
    metrics = memory.collect_system_metrics()
    assert metrics["peak_rss_gb"] == pytest.approx(2.0)
    assert metrics["vms_gb"] == pytest.approx(3.0)
    assert metrics["cpu_percent"] == pytest.approx(17.5)
    assert metrics["ui_memory_mb"] == pytest.approx(256.0)


def test_memory_tracker_samples(monkeypatch):
    values = [1.0, 1.5, 1.2]

    def fake_rss():
        return values.pop(0) if values else 1.2

    monkeypatch.setattr(memory, "rss_gb", fake_rss)

    tracker = memory.MemoryTracker()
    tracker.sample()
    tracker.sample()
    tracker.sample()

    report = tracker.report()
    assert report["samples"] == 3
    assert report["peak_rss_gb"] == pytest.approx(1.5)
    assert report["min_rss_gb"] == pytest.approx(1.0)
