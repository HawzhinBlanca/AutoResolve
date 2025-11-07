"""Behavior-driven tests for ProxyWorkflowManager."""

from datetime import datetime
from pathlib import Path

import pytest

from src.proxy.workflow_manager import ProxyFile, ProxySettings, ProxyStatus, ProxyWorkflowManager


class _NoopPool:
    """Minimal executor stub used to avoid spawning real processes during tests."""

    def __init__(self, *args, **kwargs):
        self.submitted: list = []

    def submit(self, *args, **kwargs):
        raise RuntimeError("Proxy tests should not submit background jobs")

    def shutdown(self, wait: bool = True):
        return None


@pytest.fixture()
def proxy_manager(tmp_path, monkeypatch) -> ProxyWorkflowManager:
    """Create a ProxyWorkflowManager backed by a temporary database."""

    def _factory(*args, **kwargs):
        return _NoopPool()

    monkeypatch.setattr("src.proxy.workflow_manager.ProcessPoolExecutor", _factory)
    proxy_dir = tmp_path / "proxies"
    db_path = tmp_path / "proxy.db"
    return ProxyWorkflowManager(proxy_dir=str(proxy_dir), db_path=str(db_path))


def _proxy_record(
    original: Path, proxy: Path, status: ProxyStatus = ProxyStatus.READY
) -> ProxyFile:
    """Helper to build ProxyFile dataclass instances."""
    settings = ProxySettings(
        resolution="half",
        codec="h264",
        bitrate=4000,
        quality=23,
        audio_codec="aac",
        audio_bitrate=128,
        custom_width=None,
        custom_height=None,
        preserve_aspect=True,
        hardware_accel=True,
    )
    return ProxyFile(
        proxy_id=f"proxy_{proxy.name}",
        original_path=str(original),
        proxy_path=str(proxy),
        settings=settings,
        status=status,
        file_size=1024,
        generation_time=1.0,
        created_at=datetime.utcnow(),
        error_message=None,
    )


def test_switch_to_proxy_reads_database_and_caches(monkeypatch, proxy_manager, tmp_path):
    """Ensure switch_to_proxy consults the database once, then serves from cache."""
    original = tmp_path / "media" / "clip.mov"
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_bytes(b"original-bytes")

    proxy_path = Path(proxy_manager.proxy_dir) / "clip_proxy.mp4"
    proxy_path.parent.mkdir(parents=True, exist_ok=True)
    proxy_path.write_bytes(b"proxy-bytes")

    proxy_record = _proxy_record(original, proxy_path)
    proxy_manager.database.add_proxy_file(proxy_record)

    # First lookup should hit the database and populate the cache
    resolved = proxy_manager.switch_to_proxy(str(original))
    assert resolved == str(proxy_path)
    assert proxy_manager.proxy_mapping[str(original)] == str(proxy_path)

    # Second lookup must come from the in-memory cache (no DB calls)
    def _fail(*args, **kwargs):
        raise AssertionError("switch_to_proxy should not hit the database once cached")

    monkeypatch.setattr(proxy_manager.database, "get_proxy_for_media", _fail)

    cached = proxy_manager.switch_to_proxy(str(original))
    assert cached == str(proxy_path)


def test_clean_orphaned_proxies_removes_missing_records(proxy_manager, tmp_path):
    """Proxy cleanup should delete orphaned rows/files while preserving valid entries."""
    existing_original = tmp_path / "keep.mov"
    existing_original.write_bytes(b"keep")
    orphan_original = tmp_path / "missing.mov"  # Intentionally not created

    keep_proxy_path = Path(proxy_manager.proxy_dir) / "keep_proxy.mp4"
    keep_proxy_path.parent.mkdir(parents=True, exist_ok=True)
    keep_proxy_path.write_bytes(b"keep-proxy")

    orphan_proxy_path = Path(proxy_manager.proxy_dir) / "orphan_proxy.mp4"
    orphan_proxy_path.write_bytes(b"orphan-proxy")

    proxy_manager.database.add_proxy_file(_proxy_record(existing_original, keep_proxy_path))
    proxy_manager.database.add_proxy_file(_proxy_record(orphan_original, orphan_proxy_path))

    cleaned = proxy_manager.clean_orphaned_proxies()

    assert cleaned == 1
    assert keep_proxy_path.exists()
    assert not orphan_proxy_path.exists()
    assert proxy_manager.database.get_proxy_for_media(str(existing_original))
    assert proxy_manager.database.get_proxy_for_media(str(orphan_original)) is None
