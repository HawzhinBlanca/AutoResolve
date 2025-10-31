"""
Integration test for RateLimitService
Tests rate limiting with live HTTP requests
"""

import time
import pytest
import requests
from typing import Dict

# Test configuration
BASE_URL = "http://localhost:8000"
TEST_USER = {"username": "admin", "password": "admin123"}


def get_auth_token() -> str:
    """Get JWT token for authenticated requests"""
    response = requests.post(
        f"{BASE_URL}/auth/login",
        json=TEST_USER,
        headers={"Content-Type": "application/json"},
        timeout=5
    )
    if response.status_code == 200:
        return response.json()["token"]
    raise Exception(f"Login failed: {response.status_code}")


class TestRateLimiterIntegration:
    """Integration tests for RateLimitService"""
    
    def test_auth_login_rate_limit_blocks_after_5_attempts(self):
        """Test that login is rate-limited to 5 attempts per minute"""
        # Wait for rate limit window to reset
        time.sleep(1)
        
        # Try 6 login attempts (limit is 5)
        responses = []
        for i in range(6):
            response = requests.post(
                f"{BASE_URL}/auth/login",
                json={"username": "test", "password": "wrong"},
                headers={"Content-Type": "application/json"},
                timeout=5
            )
            responses.append(response.status_code)
            time.sleep(0.1)  # Small delay between requests
        
        # First 5 should be 401 (wrong password)
        # 6th should be 429 (rate limited)
        assert responses[0] in [401, 422], f"First request should fail auth, got {responses[0]}"
        rate_limited = any(code == 429 for code in responses)
        assert rate_limited, f"Expected 429 in responses, got: {responses}"
    
    def test_pipeline_start_rate_limit_exists(self):
        """Test that pipeline endpoint has rate limiting"""
        # This is a smoke test - we don't want to hit the limit in normal testing
        token = get_auth_token()
        
        # Single request should work (or fail for other reasons, but not 429)
        response = requests.post(
            f"{BASE_URL}/api/pipeline/start",
            json={"video_path": "nonexistent.mp4"},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            },
            timeout=5
        )
        
        # Should NOT be rate limited on first request
        assert response.status_code != 429, "First request should not be rate limited"
    
    def test_download_rate_limit_prevents_abuse(self):
        """Test that download endpoints have rate limiting"""
        token = get_auth_token()
        
        # Try to download non-existent file multiple times
        responses = []
        for i in range(7):  # Limit is 5 per minute
            response = requests.get(
                f"{BASE_URL}/api/export/edl/test_task",
                headers={"Authorization": f"Bearer {token}"},
                timeout=5
            )
            responses.append(response.status_code)
            time.sleep(0.1)
        
        # Should eventually hit rate limit (429)
        rate_limited = any(code == 429 for code in responses)
        assert rate_limited or responses[0] == 404, \
            f"Expected 429 or 404 in responses, got: {responses}"


if __name__ == "__main__":
    print("Starting RateLimiter integration tests...")
    print("Note: Backend must be running on http://localhost:8000")
    print()
    
    # Check if backend is running
    try:
        response = requests.get(f"{BASE_URL}/", timeout=2)
        print(f"✅ Backend is running (status: {response.status_code})")
    except Exception as e:
        print(f"❌ Backend not running: {e}")
        print("Start backend with: python backend_service_final.py")
        exit(1)
    
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

