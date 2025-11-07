"""
Integration test for ExportService
Tests EDL and FCPXML export with live backend
"""

import asyncio
import os
from pathlib import Path

import pytest
import requests

BASE_URL = "http://localhost:8000"
TEST_USER = {"username": "admin", "password": "admin123"}


def get_auth_token() -> str:
    """Get JWT token"""
    response = requests.post(
        f"{BASE_URL}/auth/login",
        json=TEST_USER,
        headers={"Content-Type": "application/json"},
        timeout=5,
    )
    if response.status_code == 200:
        return response.json()["token"]
    raise Exception(f"Login failed: {response.status_code}")


class TestExportIntegration:
    """Integration tests for ExportService"""

    def test_edl_export_creates_valid_file(self):
        """Test EDL export via ExportService"""
        token = get_auth_token()

        # Create a mock completed task via backend's internal state
        # (In real scenario, you'd process a video first)
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        import backend_service_final as backend

        # Create mock task
        task_id = "integration_test_edl"
        asyncio.run(
            backend.state.tasks.create(
                task_id,
                {
                    "status": "completed",
                    "result": {
                        "timeline_data": [
                            {"start": 0.0, "end": 5.0, "duration": 5.0},
                            {"start": 5.0, "end": 10.0, "duration": 5.0},
                        ],
                        "fps": 30,
                    },
                },
            )
        )

        # Call export endpoint
        response = requests.post(
            f"{BASE_URL}/api/export/edl?task_id={task_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        )

        assert response.status_code == 200, f"Export failed: {response.text}"
        data = response.json()
        assert data["status"] == "exported"
        assert data["format"] == "edl"
        assert "file" in data

        # Verify file exists
        export_path = Path("exports") / data["file"]
        assert export_path.exists(), f"EDL file not created: {export_path}"

        # Verify file content
        content = export_path.read_text()
        assert "TITLE: AutoResolve Timeline" in content
        assert "FCM: NON-DROP FRAME" in content

        print(f"✅ EDL export successful: {export_path}")

        # Cleanup
        export_path.unlink()
        asyncio.run(backend.state.tasks.delete(task_id))

    def test_fcpxml_export_creates_valid_file(self):
        """Test FCPXML export via ExportService"""
        token = get_auth_token()

        # Create mock task
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        import backend_service_final as backend

        task_id = "integration_test_fcpxml"
        asyncio.run(
            backend.state.tasks.create(
                task_id,
                {
                    "status": "completed",
                    "result": {
                        "timeline_data": [
                            {"start": 0.0, "end": 3.0, "duration": 3.0},
                        ],
                        "fps": 24,
                    },
                },
            )
        )

        # Call export endpoint
        response = requests.post(
            f"{BASE_URL}/api/export/fcpxml?task_id={task_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        )

        assert response.status_code == 200, f"Export failed: {response.text}"
        data = response.json()
        assert data["status"] == "exported"
        assert data["format"] == "fcpxml"

        # Verify file
        export_path = Path(data["path"])
        assert export_path.exists(), f"FCPXML file not created: {export_path}"

        content = export_path.read_text()
        assert '<?xml version="1.0"' in content
        assert "<fcpxml version=" in content

        print(f"✅ FCPXML export successful: {export_path}")

        # Cleanup
        export_path.unlink()
        asyncio.run(backend.state.tasks.delete(task_id))


if __name__ == "__main__":
    print("Starting ExportService integration tests...")
    print("Note: Backend must be running on http://localhost:8000")
    print()

    # Check backend
    try:
        response = requests.get(f"{BASE_URL}/", timeout=2)
        print(f"✅ Backend is running")
    except Exception as e:
        print(f"❌ Backend not running: {e}")
        exit(1)

    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
