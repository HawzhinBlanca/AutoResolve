"""Tests for routers/export.py"""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routers import export as export_router
from src.routers.export import ExportResponse, Timeline, TimelineClip


@pytest.fixture(scope="module")
def client() -> TestClient:
    """FastAPI test client with export router mounted."""
    app = FastAPI()
    app.include_router(export_router.router)
    return TestClient(app)


class TestTimelineClip:
    """Test TimelineClip model"""

    def test_clip_creation(self):
        """Test creating timeline clip"""
        clip = TimelineClip(t0=0.0, t1=10.0, name="clip")

        assert clip.t0 == 0.0
        assert clip.t1 == 10.0
        assert clip.name == "clip"


class TestTimeline:
    """Test Timeline model"""

    def test_timeline_defaults(self):
        """Timeline defaults to empty clips and edl format"""
        timeline = Timeline()

        assert timeline.clips == []
        assert timeline.format == "edl"


class TestExportEndpoints:
    """Behavior-driven tests for /export/edl endpoint."""

    def _timeline_payload(self, fmt: str = "edl"):
        return {
            "clips": [
                {"t0": 0.0, "t1": 5.0, "name": "intro"},
                {"t0": 5.0, "t1": 10.0, "name": "main"},
            ],
            "video_path": "/videos/demo.mp4",
            "fps": 24,
            "format": fmt,
        }

    @patch("src.routers.export.generate_edl")
    def test_export_edl_happy_path(self, mock_generate_edl, client):
        """EDL export returns the path produced by generate_edl."""
        mock_generate_edl.return_value = {"success": True, "path": "/tmp/test.edl"}

        response = client.post("/export/edl", json=self._timeline_payload())

        assert response.status_code == 200
        assert response.json() == {"edl_path": "/tmp/test.edl"}
        mock_generate_edl.assert_called_once()

    @patch("src.routers.export.generate_fcxml")
    def test_export_fcxml_branch(self, mock_generate_fcxml, client):
        """FCXML export delegates to generate_fcxml and returns its path."""
        mock_generate_fcxml.return_value = {"success": True, "path": "/tmp/test.fcpxml"}

        response = client.post("/export/edl", json=self._timeline_payload(fmt="fcxml"))

        assert response.status_code == 200
        assert response.json() == {"edl_path": "/tmp/test.fcpxml"}
        mock_generate_fcxml.assert_called_once()

    @patch("src.routers.export.generate_edl", side_effect=RuntimeError("boom"))
    def test_export_edl_fallback_on_failure(self, mock_generate_edl, client, tmp_path):
        """When the real generator fails, the fallback file should be created."""
        response = client.post("/export/edl", json=self._timeline_payload())

        assert response.status_code == 200
        fallback_path = Path(response.json()["edl_path"])
        assert fallback_path.exists()
        assert fallback_path.read_text().startswith("TITLE: AutoResolve Edit")

        fallback_path.unlink(missing_ok=True)
        mock_generate_edl.assert_called_once()


pytestmark = pytest.mark.unit
