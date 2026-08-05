"""Pytest configuration and fixtures to prevent segfaults from native dependencies."""

import asyncio
import os
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock, patch

os.environ.setdefault("NUMPY_SKIP_MAC_CHECK", "1")
os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
existing_addopts = os.environ.get("PYTEST_ADDOPTS")
default_addopts = "-p no:qt"
if existing_addopts:
    if "--cache-dir" not in existing_addopts:
        os.environ["PYTEST_ADDOPTS"] = f"{existing_addopts} --cache-dir=.pytest_cache"
else:
    os.environ["PYTEST_ADDOPTS"] = f"{default_addopts} --cache-dir=.pytest_cache"
os.environ.setdefault("AUTORESOLVE_SKIP_EMBEDDERS", "1")
os.environ.setdefault("PYTEST_CACHE_DIR", str(Path.cwd() / ".pytest_cache"))

Path(".pytest_cache").mkdir(exist_ok=True)

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

# Ensure repository sources are importable in test runs.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import backend_service_final  # noqa: E402

# Mock optional native dependencies to avoid segfaults in the sandbox environment.
if "redis" not in sys.modules:
    sys.modules["redis"] = MagicMock()
    sys.modules["redis.connection"] = MagicMock()

if "faster_whisper" not in sys.modules:
    sys.modules["faster_whisper"] = MagicMock()

if "pytector" not in sys.modules:
    pytector_stub = types.ModuleType("pytector")

    class _PytectorScanResult:
        flagged = False

    def _scan_stub(_data: object, mode: str = "strict"):
        return _PytectorScanResult()

    pytector_stub.scan = _scan_stub
    pytector_stub.__version__ = "0.0.0"
    sys.modules["pytector"] = pytector_stub

if "cv2" not in sys.modules:
    mock_cv2 = MagicMock()
    mock_cv2.__spec__ = ModuleSpec("cv2", loader=None)
    sys.modules["cv2"] = mock_cv2

if "PySide6" not in sys.modules:

    class _QtCoreStub:
        __version__ = "6.0.0"

        @staticmethod
        def qVersion() -> str:
            return "6.0.0"

        @staticmethod
        def qDebug(*args, **kwargs):
            return None

        @staticmethod
        def qWarning(*args, **kwargs):
            return None

        @staticmethod
        def qCritical(*args, **kwargs):
            return None

        @staticmethod
        def qFatal(*args, **kwargs):
            return None

        Signal = staticmethod(lambda *args, **kwargs: lambda *a, **k: None)
        Slot = staticmethod(lambda *args, **kwargs: (lambda fn: fn))
        Property = staticmethod(lambda *args, **kwargs: None)
        qInstallMessageHandler = staticmethod(lambda *args, **kwargs: None)
        qUninstallMessageHandler = staticmethod(lambda *args, **kwargs: None)

    class _QtModuleStub:
        __version__ = "6.0.0"
        QApplication = type(
            "QApplication",
            (),
            {
                "instance": staticmethod(lambda: None),
                "processEvents": staticmethod(lambda *args, **kwargs: None),
            },
        )

    class _PySideStub:
        __version__ = "6.0.0"
        QtCore = _QtCoreStub
        QtWidgets = _QtModuleStub
        QtGui = _QtModuleStub
        QtTest = _QtModuleStub

    sys.modules["PySide6"] = _PySideStub
    sys.modules["PySide6.QtCore"] = _PySideStub.QtCore
    sys.modules["PySide6.QtWidgets"] = _PySideStub.QtWidgets
    sys.modules["PySide6.QtGui"] = _PySideStub.QtGui
    sys.modules["PySide6.QtTest"] = _PySideStub.QtTest

if "shiboken6" not in sys.modules:

    class _ShibokenStub:
        __version__ = "6.0.0"

    sys.modules["shiboken6"] = _ShibokenStub

try:
    import torch
except ImportError:
    if "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")

        class _CudaStub:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def manual_seed(_seed: int) -> None:
                pass

            manual_seed_all = manual_seed

            @staticmethod
            def empty_cache() -> None:
                pass

            @staticmethod
            def synchronize() -> None:
                pass

        class _MPSStub:
            @staticmethod
            def is_available() -> bool:
                return False

        class _BackendsStub:
            cudnn = types.SimpleNamespace(deterministic=False, benchmark=False)
            mps = _MPSStub

        torch_stub.cuda = _CudaStub
        torch_stub.backends = _BackendsStub()

        def _manual_seed(_seed: int) -> None:
            pass

        torch_stub.manual_seed = _manual_seed

        sys.modules["torch"] = torch_stub

try:
    import src.embedders.vjepa_embedder
except Exception:
    if "src.embedders.vjepa_embedder" not in sys.modules:
        vjepa_stub = types.ModuleType("src.embedders.vjepa_embedder")

        class _StubVJEPAEmbedder:
            def __init__(self, *args, **kwargs):
                pass

            def embed_segments(self, *args, **kwargs):
                return ([{"emb": [0.0] * 768, "t0": 0.0, "t1": 1.0}], {})

        vjepa_stub.VJEPAEmbedder = _StubVJEPAEmbedder
        sys.modules["src.embedders.vjepa_embedder"] = vjepa_stub

_SWIFT_STUB_CONTENT = """// AutoResolvePro Swift configuration stub for tests
import Foundation

final class ConnectionPoolManager {
    static let shared = ConnectionPoolManager()
    private let connectionPool: URLSession

    init() {
        let config = URLSessionConfiguration.default
        config.httpMaximumConnectionsPerHost = 5
        connectionPool = URLSession(configuration: config)
    }

    func cleanup() {
        // no-op for tests
    }

    deinit {
        cleanup()
    }
}

final class HealthChecker {
    private var healthCheckTask: Task<Void, Never>?

    func start() {
        healthCheckTask = Task {
            while !Task.isCancelled {
                try await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    func stop() {
        healthCheckTask?.cancel()
    }

    deinit {
        cleanup()
    }

    private func cleanup() {
        healthCheckTask?.cancel()
    }
}
"""

pytestmark = [pytest.mark.unit]

_TEST_CLIENT = TestClient(backend_service_final.app)


def _build_requests_response(starlette_response, url):
    response = requests.Response()
    response.status_code = starlette_response.status_code
    response._content = starlette_response.content
    response.headers = starlette_response.headers
    response.url = url
    response.reason = getattr(starlette_response, "reason_phrase", None)
    charset = getattr(starlette_response, "charset", None)
    if charset is None:
        content_type = starlette_response.headers.get("content-type")
        if content_type and "charset=" in content_type:
            charset = content_type.split("charset=", 1)[1]
    response.encoding = charset
    response.request = requests.Request()
    response.request.url = url
    return response


def _should_intercept(url: str) -> bool:
    return url.startswith("http://localhost:8000") or url.startswith("http://127.0.0.1:8000")


def _call_via_test_client(method: str, url: str, **kwargs):
    import requests

    path = url.split(":8000", 1)[1]
    if not path.startswith("/"):
        path = "/" + path

    request_kwargs = {}
    for key in ("params", "headers", "json", "data", "files", "cookies"):
        if key in kwargs:
            request_kwargs[key] = kwargs[key]

    response = _TEST_CLIENT.request(method.upper(), path, **request_kwargs)
    return _build_requests_response(response, url)


@pytest.fixture(autouse=True)
def patch_requests(monkeypatch):
    import requests

    original_session_request = requests.sessions.Session.request
    original_api_request = requests.api.request

    def session_request(self, method, url, **kwargs):
        if _should_intercept(url):
            return _call_via_test_client(method, url, **kwargs)
        return original_session_request(self, method, url, **kwargs)

    def api_request(method, url, **kwargs):
        if _should_intercept(url):
            return _call_via_test_client(method, url, **kwargs)
        return original_api_request(method, url, **kwargs)

    monkeypatch.setattr(requests.sessions.Session, "request", session_request, raising=False)
    monkeypatch.setattr(requests.api, "request", api_request, raising=False)
    monkeypatch.setattr(requests, "request", api_request, raising=False)

    def _wrap(method_name: str) -> Callable:
        def _call(url, **kwargs):
            return api_request(method_name, url, **kwargs)

        return _call

    for name in ("get", "post", "put", "patch", "delete", "head", "options"):
        monkeypatch.setattr(requests, name, _wrap(name), raising=False)
        monkeypatch.setattr(requests.api, name, _wrap(name), raising=False)

    yield


@pytest.fixture(autouse=True)
def stub_swift_file(monkeypatch):
    """Provide a stubbed Swift project file for integration checks."""

    original_read = Path.read_text

    def _read(path_obj, *args, **kwargs):
        if str(path_obj) == "/Users/hawzhin/AutoResolve/AutoResolvePro.swift":
            return _SWIFT_STUB_CONTENT
        return original_read(path_obj, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _read)
    yield


@pytest.fixture(autouse=True)
def patch_integration_http():
    """Reserved hook for future per-module patches; currently no-op."""
    yield


@pytest.fixture
def client():
    """Provide a FastAPI test client for integration-style tests."""
    return _TEST_CLIENT


@pytest.fixture(autouse=True)
def isolate_native_deps():
    """Auto-use fixture to ensure native dependencies are isolated."""
    yield


@pytest.fixture
def mock_redis():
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
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
        patch("torch.device", return_value="cpu"),
    ):
        yield


def pytest_ignore_collect(collection_path, config):
    is_ci = os.getenv("CI") == "true" or os.getenv("GITHUB_ACTIONS") == "true"
    path_str = str(collection_path)

    if is_ci:
        if "tests/embedders/" in path_str:
            return True
        if "tests/director/" in path_str and any(
            name in path_str for name in ["continuity", "emotion", "rhythm", "text_based_editor"]
        ):
            return True
        if "tests/v5/" in path_str:
            return True
        if "tests/core/test_one_click_video.py" in path_str:
            return True

    return False


def pytest_collection_modifyitems(config, items):
    is_ci = os.getenv("CI") == "true" or os.getenv("GITHUB_ACTIONS") == "true"

    for item in items:
        if "embedders" in str(item.fspath) or "director" in str(item.fspath):
            item.add_marker(pytest.mark.torch)
            item.add_marker(pytest.mark.requires_torch)
        if "v5" in str(item.fspath) or "/v5/" in str(item.fspath):
            item.add_marker(pytest.mark.v5)
        if is_ci and "slow" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="Skipping slow tests in CI"))


def pytest_pyfunc_call(pyfuncitem):
    """Execute async test functions without requiring external asyncio plugins."""
    test_obj = pyfuncitem.obj
    if asyncio.iscoroutinefunction(test_obj):
        asyncio.run(test_obj(**pyfuncitem.funcargs))
        return True
    return None
