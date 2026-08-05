"""
Unit tests for modular APIRouters (health, auth, timeline, render)
"""

import pytest
from fastapi.testclient import TestClient

from backend_service_final import app

client = TestClient(app)


class TestHealthRouter:
    """Test health router endpoints"""

    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert "checks" in data

    def test_api_health(self):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True

    def test_metrics(self):
        response = client.get("/health/metrics")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestAuthRouter:
    """Test auth router endpoints"""

    def test_login_invalid(self):
        response = client.post(
            "/auth/login",
            json={"username": "wrong_user", "password": "wrong_password"},
        )
        # Should return 401 or invalid response
        assert response.status_code in (401, 400, 422)


class TestTimelineRouter:
    """Test timeline router endpoints"""

    def test_list_timelines(self):
        response = client.get("/api/timeline/list")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"


class TestRenderRouter:
    """Test render router endpoints"""

    def test_export_fcpxml(self):
        response = client.post(
            "/api/export/fcpxml",
            json={"export_type": "fcpxml", "output_path": "artifacts/test.fcpxml"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


pytestmark = pytest.mark.unit
