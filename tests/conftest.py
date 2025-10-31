"""Pytest configuration and fixtures to prevent segfaults from native dependencies"""

import sys
from unittest.mock import MagicMock, patch

import pytest

# Mock native dependencies BEFORE any imports to prevent segfaults
# These modules can cause segfaults if not properly initialized

# Mock Redis (commonly imported by services)
if "redis" not in sys.modules:
    sys.modules["redis"] = MagicMock()
    sys.modules["redis.connection"] = MagicMock()

# Mock PyTorch if needed (some tests might trigger imports)
if "torch" not in sys.modules:
    sys.modules["torch"] = MagicMock()
    sys.modules["torch.cuda"] = MagicMock()
    sys.modules["torch.backends"] = MagicMock()
    sys.modules["torch.backends.mps"] = MagicMock()

# Mock faster-whisper if needed
if "faster_whisper" not in sys.modules:
    sys.modules["faster_whisper"] = MagicMock()

# Mock PyAV (av) if needed
if "av" not in sys.modules:
    sys.modules["av"] = MagicMock()

# Global pytest markers
pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def isolate_native_deps():
    """
    Auto-use fixture to ensure native dependencies are isolated.
    This prevents segfaults by mocking native deps before test execution.
    """
    # Additional mocking can be done here if needed
    yield


@pytest.fixture
def mock_redis():
    """Fixture for mocking Redis in tests"""
    with patch("redis.Redis") as mock_redis_class:
        mock_client = MagicMock()
        mock_client.ping.return_value = True
        mock_client.get.return_value = None
        mock_client.setex.return_value = True
        mock_client.delete.return_value = 0
        mock_client.info.return_value = {}
        mock_redis_class.return_value = mock_client
        yield mock_client


@pytest.fixture
def mock_torch():
    """Fixture for mocking PyTorch in tests"""
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
        patch("torch.device", return_value="cpu"),
    ):
        yield
