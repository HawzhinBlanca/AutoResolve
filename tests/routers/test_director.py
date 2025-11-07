"""Tests for routers/director.py"""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routers import director as director_router
from src.services.planning_service import PlanEditsResult, PlanningError


@pytest.fixture(scope="module")
def client() -> TestClient:
    """FastAPI test client with director router mounted."""
    app = FastAPI()
    app.include_router(director_router.router)
    return TestClient(app)


class TestPlanEndpoint:
    """Behavior-driven tests for POST /plan."""

    def _video(self, tmp_path: Path) -> str:
        video = tmp_path / "input.mp4"
        video.write_bytes(b"fake-video")
        return str(video)

    @patch("src.routers.director._planner.plan_edits", new_callable=AsyncMock)
    def test_plan_success(self, mock_plan_edits, client, tmp_path):
        """Successful planning returns structured edits and proof."""
        mock_plan_edits.return_value = PlanEditsResult(
            edits=[{"action_type": "cut", "params": {"start": 0, "end": 5}}],
            features=[0.1, 0.2],
            weights=[0.3, 0.7],
        )

        payload = {"goal": "tight", "context": {"video_path": self._video(tmp_path)}}
        response = client.post("/plan", json=payload)

        assert response.status_code == 200
        body = response.json()
        assert body["edits"][0]["action_type"] == "cut"
        assert body["proof"]["features"] == [0.1, 0.2]
        mock_plan_edits.assert_awaited_once()

    def test_plan_missing_video_path(self, client):
        """Missing video_path should yield HTTP 400."""
        payload = {"goal": "tight", "context": {}}
        response = client.post("/plan", json=payload)

        assert response.status_code == 400
        assert response.json()["detail"] == "Valid video_path required in context"

    @patch("src.routers.director._planner.plan_edits", new_callable=AsyncMock)
    def test_plan_propagates_planning_error(self, mock_plan_edits, client, tmp_path):
        """PlanningError from service is converted to an HTTP response."""
        mock_plan_edits.side_effect = PlanningError("bad input", status_code=422)

        payload = {"goal": "tight", "context": {"video_path": self._video(tmp_path)}}
        response = client.post("/plan", json=payload)

        assert response.status_code == 422
        assert response.json()["detail"]["error"] == "bad input"


class TestVersionEndpoint:
    """Tests for GET /version."""

    def test_version_uses_env(self, client, monkeypatch):
        monkeypatch.setenv("BACKEND_VERSION", "9.9.9")

        response = client.get("/version")

        assert response.status_code == 200
        assert response.json() == {"backend": "autorez", "ver": "9.9.9"}


pytestmark = pytest.mark.unit
