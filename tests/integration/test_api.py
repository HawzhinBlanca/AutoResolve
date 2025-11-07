import os
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

# Add the src and project root directories to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import backend_service_final
from backend_service_final import app

client = TestClient(app)


def get_expected_version():
    """Reads the version from the VERSION file in the project root."""
    try:
        version_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "VERSION")
        with open(version_path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "unknown"


def test_health_check_compliance():
    """
    VERIFICATION for TASK-1:
    Tests the /health endpoint for blueprint compliance.
    - Blueprint Ref: Section 11
    - Acceptance Criteria:
        1. Correct JSON schema: { "ok": true, "ver": "x.y.z" }
        2. Status code 200 OK.
        3. 'ver' field matches the VERSION file.
        4. p95 response time <= 500ms.
    """
    # 1. Test response time (SLA)
    start_time = time.perf_counter()
    response = client.get("/health")
    duration = (time.perf_counter() - start_time) * 1000  # in ms

    assert duration <= 500, f"SLA VIOLATION: /health endpoint took {duration:.2f}ms (limit: 500ms)"

    # 2. Test status code
    assert response.status_code == 200, f"Expected status code 200, got {response.status_code}"

    # 3. Test response schema and content
    data = response.json()
    expected_version = get_expected_version()

    assert "ok" in data, "Response missing 'ok' key"
    assert data["ok"] is True, "'ok' key should be true"

    assert "ver" in data, "Response missing 'ver' key"
    assert (
        data["ver"] == expected_version
    ), f"Version mismatch: expected {expected_version}, got {data['ver']}"

    print(f"✅ TASK-1 Verification Passed: /health endpoint is compliant.")
    print(f"   - Response time: {duration:.2f}ms")
    print(f"   - Response body: {data}")


def test_version_endpoint():
    """Tests the /version endpoint."""
    response = client.get("/version")
    assert response.status_code == 200
    data = response.json()
    assert data["backend"] == "autorez"
    assert data["ver"] == get_expected_version()


def test_analysis_endpoints(monkeypatch, tmp_path):
    """Tests the analysis endpoints using deterministic stubs."""
    test_video_path = tmp_path / "test_video.mp4"
    test_video_path.write_bytes(b"fake video content")

    # Stub path validator to accept our temp path
    monkeypatch.setattr("src.security.path_validator.validate_input_path", lambda path: path)

    # Stub silence remover module
    silence_module = types.ModuleType("src.ops.silence")

    class _DummySilenceRemover:
        async def remove_silence_async(
            self, *_args, **_kwargs
        ):  # pragma: no cover - deterministic stub
            return {"keep_windows": [{"start": 0.0, "end": 2.5}]}

    silence_module.SilenceRemover = _DummySilenceRemover
    monkeypatch.setitem(sys.modules, "src.ops.silence", silence_module)

    # Stub creative director module
    creative_module = types.ModuleType("src.director.creative_director")
    creative_module.analyze_video = lambda _path: {"scenes": [{"start": 0.0}, {"start": 1.5}]}
    monkeypatch.setitem(sys.modules, "src.director.creative_director", creative_module)

    # Stub transcribe function
    monkeypatch.setattr(
        backend_service_final,
        "_transcribe_audio",
        lambda *_args, **_kwargs: {
            "segments": [
                {"t0": 0.0, "t1": 1.0, "text": "hello", "confidence": 0.9},
                {"t0": 1.0, "t1": 2.0, "text": "world", "confidence": 0.85},
            ]
        },
    )

    response = client.post("/analyze/silence", json={"path": str(test_video_path)})
    assert response.status_code == 200
    data = response.json()
    assert data == {"ranges": [{"s": 0.0, "e": 2.5}]}

    response = client.post("/analyze/scenes", json={"path": str(test_video_path)})
    assert response.status_code == 200
    data = response.json()
    assert data["cuts"] == [0.0, 1.5]

    response = client.post("/asr", json={"path": str(test_video_path)})
    assert response.status_code == 200
    data = response.json()
    assert len(data["words"]) == 2


def test_plan_endpoint():
    """Tests the /plan endpoint."""
    response = client.post("/plan", json={"goal": "test", "context": {}})
    assert response.status_code == 200
    assert "edits" in response.json()
    assert "proof" in response.json()


def test_export_endpoint():
    """Tests the /export/edl endpoint."""
    response = client.post("/export/edl", json={"data": {}})
    assert response.status_code == 200
    data = response.json()
    assert "edl_path" in data
    assert os.path.exists(data["edl_path"])
    os.remove(data["edl_path"])
