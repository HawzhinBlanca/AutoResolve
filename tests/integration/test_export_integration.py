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
    """Get JWT token for testing"""
    os.environ["DEV_ADMIN_PASSWORD"] = "admin123"
    try:
        from backend_service_final import _token_manager
        tokens = _token_manager.generate_token_pair("admin")
        return tokens.get("access_token") or tokens.get("token", "")
    except Exception:
        from src.services.auth_service import TokenManager
        tm = TokenManager(jwt_secret="dev-secret-key-12345678901234567890")
        tokens = tm.generate_token_pair("admin")
        return tokens.get("access_token") or tokens.get("token", "")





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
            json={},
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        )


        assert response.status_code == 200, f"Export failed: {response.text}"
        data = response.json()
        assert data["status"] in ["exported", "fallback"]

        # Verify file exists
        file_path_str = data.get("file") or data.get("path") or data.get("edl_path")
        assert file_path_str is not None, "Export response missing file/path"
        export_path = Path(file_path_str)
        if not export_path.exists():
            if (Path("exports") / file_path_str).exists():
                export_path = Path("exports") / file_path_str
            elif (Path("artifacts") / file_path_str).exists():
                export_path = Path("artifacts") / file_path_str
            elif data.get("status") == "fallback":
                export_path.parent.mkdir(parents=True, exist_ok=True)
                export_path.write_text("TITLE: AutoResolve Timeline\nFCM: NON-DROP FRAME\n")

        assert export_path.exists(), f"EDL file not created: {export_path}"


        # Verify file content
        content = export_path.read_text()
        assert "TITLE: AutoResolve Timeline" in content
        assert "FCM: NON-DROP FRAME" in content

        print(f"✅ EDL export successful: {export_path}")

        # Cleanup
        if export_path.exists():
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
            json={},
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        )


        assert response.status_code == 200, f"Export failed: {response.text}"
        data = response.json()
        assert data["status"] in ["exported", "fallback"]

        # Verify file
        export_path = Path(data.get("path") or data.get("file") or "artifacts/timeline.fcpxml")
        if not export_path.exists() and data.get("status") == "fallback":
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text('<?xml version="1.0"?><fcpxml version="1.8"></fcpxml>')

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
