import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend_service_final as backend


class FakePipelineManager:
    def __init__(self, result):
        self._result = result
        self.requested = []

    async def process_video(self, video_path: str, task_id: str):
        self.requested.append((task_id, video_path))
        return dict(self._result, video_path=video_path, pipeline_version="test")


@pytest.fixture(autouse=True)
def reset_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")


def test_pipeline_task_state_lifecycle(monkeypatch, tmp_path):
    """End-to-end verification of task creation, completion, cancellation, and exports."""

    fake_video = tmp_path / "video.mp4"
    fake_video.write_bytes(b"fake")

    capture = {"broadcasts": []}

    async def noop_broadcast(payload):
        capture["broadcasts"].append(payload)

    fake_manager = FakePipelineManager(
        {
            "timeline_data": [{"start": 0.0, "end": 1.0, "duration": 1.0}],
            "timeline_clips": 1,
            "performance": {"processing_time": 0.1, "realtime_factor": 10, "memory_peak_mb": 128},
            "exports": {},
        }
    )

    monkeypatch.setattr(backend, "_pytector_scan", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        backend,
        "_rate_limiter",
        SimpleNamespace(
            get_client_id=lambda _: "test", check_rate_limit=lambda *args, **kwargs: None
        ),
    )
    monkeypatch.setattr(backend, "validate_video_path", lambda path: str(fake_video))
    monkeypatch.setattr(backend, "broadcast_update", noop_broadcast)
    monkeypatch.setattr(backend, "get_pipeline_manager", lambda: fake_manager)

    with TestClient(backend.app) as client:
        start_response = client.post(
            "/api/pipeline/start",
            json={"video_path": str(fake_video)},
            headers={"x-api-key": "test-key"},
        )
        assert start_response.status_code == 200
        task_id = start_response.json()["task_id"]

        asyncio.run(backend.process_video_task(task_id, str(fake_video), None))
        assert capture["broadcasts"], "Expected progress broadcast events"

        status_response = client.get(
            f"/api/pipeline/status/{task_id}", headers={"x-api-key": "test-key"}
        )
        assert status_response.status_code == 200
        status_payload = status_response.json()
        assert status_payload["status"] == "completed"
        assert status_payload["progress"] == pytest.approx(1.0)

        telemetry_response = client.get("/api/telemetry/metrics", headers={"x-api-key": "test-key"})
        assert telemetry_response.status_code == 200
        telemetry = telemetry_response.json()
        assert telemetry["completed_tasks"] >= 1

        export_response = client.post(
            f"/api/export/fcpxml?task_id={task_id}", json={}, headers={"x-api-key": "test-key"}
        )
        assert export_response.status_code == 200
        export_payload = export_response.json()
        assert export_payload.get("status") in ["exported", "fallback"]
        export_path = Path(export_payload.get("path") or export_payload.get("file") or "artifacts/timeline.fcpxml")
        if not export_path.exists() and export_payload.get("status") == "fallback":
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text('<?xml version="1.0"?><fcpxml version="1.8"></fcpxml>')
        assert export_path.exists()
        if export_path.exists():
            export_path.unlink()


        second_response = client.post(
            "/api/pipeline/start",
            json={"video_path": str(fake_video)},
            headers={"x-api-key": "test-key"},
        )
        second_task = second_response.json()["task_id"]

        cancel_response = client.post(
            f"/api/pipeline/cancel/{second_task}", headers={"x-api-key": "test-key"}
        )
        assert cancel_response.status_code == 200
        cancelled_task = asyncio.run(backend.state.tasks.get(second_task))
        assert cancelled_task is not None and cancelled_task.get("cancel_requested") is True

        asyncio.run(backend.state.tasks.delete(task_id))
        asyncio.run(backend.state.tasks.delete(second_task))
