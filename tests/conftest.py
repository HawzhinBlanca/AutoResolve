"""Pytest configuration and fixtures to prevent segfaults from native dependencies"""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Mock native dependencies BEFORE any imports to prevent segfaults
# These modules can cause segfaults if not properly initialized

# Mock Redis (commonly imported by services)
if "redis" not in sys.modules:
    sys.modules["redis"] = MagicMock()
    sys.modules["redis.connection"] = MagicMock()

# Mock PyTorch if needed (some tests might trigger imports)
if "torch" not in sys.modules:
    mock_torch = MagicMock()
    mock_torch.cuda = MagicMock()
    mock_torch.cuda.is_available = MagicMock(return_value=False)
    mock_torch.backends = MagicMock()
    mock_torch.backends.mps = MagicMock()
    mock_torch.backends.mps.is_available = MagicMock(return_value=False)
    mock_torch.device = MagicMock(return_value="cpu")
    mock_torch.nn = MagicMock()
    mock_torch.nn.Module = MagicMock()
    mock_torch.optim = MagicMock()
    mock_torch.optim.Adam = MagicMock()
    mock_torch.utils = MagicMock()
    mock_torch.utils.checkpoint = MagicMock()
    mock_torch.utils.checkpoint.checkpoint = MagicMock(
        side_effect=lambda func, *args, **kwargs: func(*args, **kwargs)
    )
    sys.modules["torch"] = mock_torch
    sys.modules["torch.cuda"] = mock_torch.cuda
    sys.modules["torch.backends"] = mock_torch.backends
    sys.modules["torch.backends.mps"] = mock_torch.backends.mps
    sys.modules["torch.nn"] = mock_torch.nn
    sys.modules["torch.optim"] = mock_torch.optim
    sys.modules["torch.utils"] = mock_torch.utils
    sys.modules["torch.utils.checkpoint"] = mock_torch.utils.checkpoint

# Mock faster-whisper if needed
if "faster_whisper" not in sys.modules:
    sys.modules["faster_whisper"] = MagicMock()

# Mock audio processing libraries
if "librosa" not in sys.modules:
    mock_librosa = MagicMock()
    mock_librosa.load = MagicMock(return_value=(np.zeros(48000), 48000))
    mock_librosa.effects = MagicMock()
    mock_librosa.effects.pitch_shift = MagicMock(side_effect=lambda x, **kw: x)
    mock_librosa.effects.time_stretch = MagicMock(side_effect=lambda x, **kw: x)
    mock_librosa.stft = MagicMock(return_value=np.zeros((1025, 100), dtype=complex))
    mock_librosa.istft = MagicMock(return_value=np.zeros(48000))
    mock_librosa.display = MagicMock()
    sys.modules["librosa"] = mock_librosa
    sys.modules["librosa.display"] = mock_librosa.display

if "soundfile" not in sys.modules:
    mock_sf = MagicMock()
    mock_sf.write = MagicMock()
    sys.modules["soundfile"] = mock_sf

if "torchaudio" not in sys.modules:
    sys.modules["torchaudio"] = MagicMock()
    sys.modules["torchaudio.functional"] = MagicMock()
    sys.modules["torchaudio.transforms"] = MagicMock()

if "pyloudnorm" not in sys.modules:
    mock_pyln = MagicMock()
    mock_meter = MagicMock()
    mock_meter.integrated_loudness = MagicMock(return_value=-23.0)
    mock_pyln.Meter = MagicMock(return_value=mock_meter)
    sys.modules["pyloudnorm"] = mock_pyln

# Mock PyAV (av) if needed
if "av" not in sys.modules:
    mock_av = MagicMock()
    mock_av.__spec__ = None  # Prevent __spec__ errors
    mock_container = MagicMock()
    mock_container.duration = None
    mock_container.close = MagicMock()
    mock_av.open = MagicMock(return_value=mock_container)
    sys.modules["av"] = mock_av

# Mock scipy if needed (signal processing)
if "scipy" not in sys.modules:
    mock_scipy = MagicMock()
    mock_scipy.signal = MagicMock()

    def mock_lfilter(b, a, x):
        """Mock lfilter that returns the input array"""
        if isinstance(x, np.ndarray):
            return x.copy()
        return x

    mock_scipy.signal.lfilter = mock_lfilter
    mock_scipy.fft = MagicMock()

    def mock_fft(x, **kw):
        """Mock fft that returns complex array"""
        if isinstance(x, np.ndarray):
            return np.fft.fft(x)
        return x

    def mock_ifft(x, **kw):
        """Mock ifft that returns array"""
        if isinstance(x, np.ndarray):
            return np.fft.ifft(x).real
        return x

    mock_scipy.fft.fft = mock_fft
    mock_scipy.fft.fftfreq = MagicMock(return_value=np.linspace(0, 1, 1024))
    mock_scipy.fft.ifft = mock_ifft
    # Add scipy.interpolate for LUT manager
    mock_scipy.interpolate = MagicMock()
    mock_scipy.interpolate.RegularGridInterpolator = MagicMock()
    sys.modules["scipy"] = mock_scipy
    sys.modules["scipy.signal"] = mock_scipy.signal
    sys.modules["scipy.fft"] = mock_scipy.fft
    sys.modules["scipy.interpolate"] = mock_scipy.interpolate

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


def pytest_ignore_collect(collection_path, config):
    """
    Ignore collection of torch-dependent test files in CI.
    This prevents ImportError from torch before tests are marked.
    """
    import os

    is_ci = os.getenv("CI") == "true" or os.getenv("GITHUB_ACTIONS") == "true"

    path_str = str(collection_path)

    # Skip torch-dependent modules in CI
    if is_ci:
        # Skip embedder tests
        if "tests/embedders/" in path_str:
            return True

        # Skip director tests (torch dependency)
        if "tests/director/" in path_str and any(
            name in path_str for name in ["continuity", "emotion", "rhythm", "text_based_editor"]
        ):
            return True

        # Skip v5 tests (experimental)
        if "tests/v5/" in path_str:
            return True

        # Skip core tests with v5 dependencies
        if "tests/core/test_one_click_video.py" in path_str:
            return True

    return False


def pytest_collection_modifyitems(config, items):
    """
    Modify test collection to handle environment-specific tests.
    Mark tests for documentation purposes.
    """
    import os

    is_ci = os.getenv("CI") == "true" or os.getenv("GITHUB_ACTIONS") == "true"

    for item in items:
        # Mark torch-dependent tests
        if "embedders" in str(item.fspath) or "director" in str(item.fspath):
            item.add_marker(pytest.mark.torch)
            item.add_marker(pytest.mark.requires_torch)

        # Mark v5 feature tests
        if "v5" in str(item.fspath) or "/v5/" in str(item.fspath):
            item.add_marker(pytest.mark.v5)
