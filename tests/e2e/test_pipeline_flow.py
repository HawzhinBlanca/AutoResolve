import asyncio
import sys
import types
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


def _install_torch_stubs():
    torch_stub = types.ModuleType("torch")
    torch_stub.__dict__["__version__"] = "0.0-stub"

    def manual_seed(seed):  # noqa: D401 - simple stub
        return None

    torch_stub.manual_seed = manual_seed

    class _Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def manual_seed(seed):
            return None

        @staticmethod
        def manual_seed_all(seed):
            return None

        @staticmethod
        def empty_cache():
            return None

        @staticmethod
        def synchronize():
            return None

    class _Cudnn:
        deterministic = False
        benchmark = False

    class _Mps:
        @staticmethod
        def is_available():
            return False

    class _Backends:
        cudnn = _Cudnn()
        mps = _Mps()

    torch_stub.cuda = _Cuda()
    torch_stub.backends = _Backends()

    sys.modules["torch"] = torch_stub
    sys.modules["torchvision"] = types.ModuleType("torchvision")
    sys.modules["torchaudio"] = types.ModuleType("torchaudio")


def _install_backend_stubs():
    """Inject lightweight stubs for heavy modules before importing backend."""

    silence_mod = types.ModuleType("src.ops.silence")

    class _StubSilence:
        async def remove_silence_async(self, video_path: str, output_path: str | None = None):
            return {
                "keep_windows": [{"start": 0.0, "end": 1.0}],
                "silence_segments": [],
                "total_duration": 1.0,
                "speech_duration": 1.0,
                "silence_duration": 0.0,
                "processing_time": 0.01,
            }

    silence_mod.SilenceRemover = _StubSilence  # type: ignore[attr-defined]
    sys.modules.setdefault("src.ops.silence", silence_mod)

    director_mod = types.ModuleType("src.director.creative_director")

    def _stub_analyze(video_path: str):
        return {"scenes": [[0.0, 1.0]], "_metadata": {}}

    director_mod.analyze_video = _stub_analyze  # type: ignore[attr-defined]
    sys.modules.setdefault("src.director.creative_director", director_mod)

    broll_mod = types.ModuleType("src.broll.selector")

    class _StubSelector:
        def select_broll(self, *args, **kwargs):
            return ({"selections": []}, {"processing_time_s": 0.05})

    broll_mod.BrollSelector = _StubSelector  # type: ignore[attr-defined]
    sys.modules.setdefault("src.broll.selector", broll_mod)


_install_torch_stubs()
_install_backend_stubs()

import backend_service_final as backend


@pytest.fixture(autouse=True)
def reset_state(tmp_path, monkeypatch):
    """Isolate global state between tests."""
    backend.state.tasks.clear()
    backend.state.progress_rev = 0
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path / "exports"))

    async def noop_broadcast(data):  # suppress websocket fan-out
        return 1

    monkeypatch.setattr(backend, "broadcast_update", noop_broadcast)

    yield


def _completed_result():
    return {
        "timeline_clips": 2,
        "timeline_data": [
            {"id": "clip-1", "start": 0.0, "end": 1.5, "duration": 1.5, "track": "V1"},
            {"id": "clip-2", "start": 1.5, "end": 3.0, "duration": 1.5, "track": "V2"},
        ],
        "performance": {"processing_time": 2.3, "realtime_factor": 120, "memory_peak_mb": 512},
        "exports": {
            "fcpxml": "fcpxml_path",
            "edl": "edl_path",
            "json": "json_path",
        },
    }


def test_pipeline_start_and_status(monkeypatch):
    """End-to-end happy path covering upload, start, background completion, and status."""
    client = TestClient(backend.app)

    # Upload fake video
    upload_resp = client.post(
        "/api/upload",
        files={"file": ("sample.mp4", b"0000", "video/mp4")},
    )
    assert upload_resp.status_code == 200
    video_path = upload_resp.json()["path"]

    # Prevent real background scheduling
    monkeypatch.setattr(backend.asyncio, "create_task", lambda coro: None)

    async def fake_process_video_task(task_id: str, video: str, settings):
        assert video == video_path
        task = backend.state.tasks[task_id]
        task.update(
            {
                "status": "completed",
                "result": _completed_result(),
                "progress": 1.0,
            }
        )

    monkeypatch.setattr(backend, "process_video_task", fake_process_video_task)

    start_resp = client.post(
        "/api/pipeline/start",
        json={"video_path": video_path},
        headers={"x-api-key": "test"},
    )
    assert start_resp.status_code == 200
    task_id = start_resp.json()["task_id"]

    # Manually execute the patched background task
    asyncio.run(backend.process_video_task(task_id, video_path, None))

    status_resp = client.get(
        f"/api/pipeline/status/{task_id}",
        headers={"x-api-key": "test"},
    )
    assert status_resp.status_code == 200
    payload = status_resp.json()
    assert payload["status"] == "completed"
    assert payload["result"]["timeline_clips"] == 2
    assert payload["result"]["performance"]["realtime_factor"] == 120


def test_pipeline_cancellation_flow(monkeypatch):
    """Cancellation should flip task status and stop processing results."""
    client = TestClient(backend.app)

    backend.state.tasks["task_cancel"] = {
        "status": "processing",
        "progress": 0.2,
        "cancel_requested": True,
    }

    async def fake_process(task_id: str, video_path: str, settings):
        raise RuntimeError("cancelled")

    monkeypatch.setattr(backend.pipeline_manager, "process_video", fake_process)

    # Because we mark cancel_requested upfront, the task should return cancelled
    asyncio.run(backend.process_video_task("task_cancel", "video.mp4", None))

    status_resp = client.get(
        "/api/pipeline/status/task_cancel",
        headers={"x-api-key": "test"},
    )
    body = status_resp.json()
    assert body["status"] == "cancelled"
    assert body.get("result") is None
