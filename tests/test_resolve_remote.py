"""
Comprehensive tests for ResolveRemote - Full Resolve API integration
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path

from src.resolve.resolve_remote import (
    ResolveRemote,
    ResolveClip,
    ResolveMarker,
    TimelineInfo,
    ResolveConnectionError,
    ResolveAPIError,
)


@pytest.fixture
def mock_resolve_api():
    """Mock Resolve API for testing"""
    mock_resolve = Mock()
    mock_project_manager = Mock()
    mock_project = Mock()
    mock_timeline = Mock()
    mock_media_pool = Mock()

    # Setup mock chain
    mock_resolve.GetProjectManager.return_value = mock_project_manager
    mock_resolve.GetVersion.return_value = [18, 5, 0]

    mock_project_manager.GetCurrentProject.return_value = mock_project
    mock_project_manager.CreateProject.return_value = mock_project

    mock_project.GetMediaPool.return_value = mock_media_pool
    mock_project.SetRenderSettings.return_value = True
    mock_project.AddRenderJob.return_value = "job_123"
    mock_project.StartRendering.return_value = True
    mock_project.IsRenderingInProgress.return_value = False
    mock_project.GetRenderJobStatus.return_value = {"status": "complete"}

    mock_media_pool.CreateEmptyTimeline.return_value = mock_timeline
    mock_media_pool.ImportMedia.return_value = [Mock()]
    mock_media_pool.AppendToTimeline.return_value = True

    mock_timeline.SetSetting.return_value = True
    mock_timeline.GetName.return_value = "Test Timeline"
    mock_timeline.GetSetting.side_effect = lambda key: {
        "timelineFrameRate": "30.0",
        "timelineResolutionWidth": "1920",
        "timelineResolutionHeight": "1080",
    }.get(key)
    mock_timeline.GetEndFrame.return_value = 3000
    mock_timeline.GetTrackCount.return_value = 3
    mock_timeline.AddMarker.return_value = True

    return mock_resolve, mock_project, mock_timeline, mock_media_pool


class TestResolveRemote:
    """Test suite for ResolveRemote class"""

    def test_init(self):
        """Test ResolveRemote initialization"""
        remote = ResolveRemote()

        assert remote.resolve is None
        assert remote.connected is False
        assert remote._connection_attempts == 0
        assert remote._max_attempts == 3

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_connect_success(self, mock_import, mock_resolve_api):
        """Test successful connection to Resolve"""
        mock_resolve, mock_project, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        result = remote.connect(retry=False)

        assert result is True
        assert remote.connected is True
        assert remote.resolve == mock_resolve
        assert remote.current_project == mock_project
        mock_resolve.GetProjectManager.assert_called_once()

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_connect_failure(self, mock_import):
        """Test connection failure"""
        mock_import.side_effect = ImportError("API not found")

        remote = ResolveRemote()

        with pytest.raises(ResolveConnectionError):
            remote.connect(retry=False)

        assert remote.connected is False

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_connect_already_connected(self, mock_import, mock_resolve_api):
        """Test connecting when already connected"""
        mock_resolve, _, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        # Second connection should return immediately
        result = remote.connect(retry=False)

        assert result is True
        # GetProjectManager should only be called once
        assert mock_resolve.GetProjectManager.call_count == 1

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_get_version(self, mock_import, mock_resolve_api):
        """Test getting Resolve version"""
        mock_resolve, _, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        version = remote.get_version()

        assert version == "18.5.0"
        mock_resolve.GetVersion.assert_called_once()

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_create_timeline(self, mock_import, mock_resolve_api):
        """Test timeline creation"""
        mock_resolve, _, mock_timeline, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        timeline = remote.create_timeline(
            "Test Timeline", frame_rate=24.0, resolution=(3840, 2160)
        )

        assert timeline == mock_timeline
        assert remote.current_timeline == mock_timeline
        mock_timeline.SetSetting.assert_any_call("timelineFrameRate", "24.0")

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_add_clip(self, mock_import, mock_resolve_api):
        """Test adding clip to timeline"""
        mock_resolve, _, mock_timeline, mock_media_pool = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        clip = ResolveClip(
            media_path="/path/to/video.mp4",
            start_frame=0,
            end_frame=100,
            track_index=1,
        )

        result = remote.add_clip(mock_timeline, clip)

        assert result is True
        mock_media_pool.ImportMedia.assert_called_once_with(["/path/to/video.mp4"])
        mock_media_pool.AppendToTimeline.assert_called_once()

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_add_marker(self, mock_import, mock_resolve_api):
        """Test adding marker to timeline"""
        mock_resolve, _, mock_timeline, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        marker = ResolveMarker(
            frame=100, color="Blue", name="Test Marker", note="Test note"
        )

        result = remote.add_marker(mock_timeline, marker)

        assert result is True
        mock_timeline.AddMarker.assert_called_once_with(
            100, "Blue", "Test Marker", "Test note", 1
        )

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_get_timeline_info(self, mock_import, mock_resolve_api):
        """Test getting timeline info"""
        mock_resolve, _, mock_timeline, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)
        remote.current_timeline = mock_timeline

        info = remote.get_timeline_info()

        assert isinstance(info, TimelineInfo)
        assert info.name == "Test Timeline"
        assert info.frame_rate == 30.0
        assert info.width == 1920
        assert info.height == 1080
        assert info.duration_frames == 3000
        assert info.track_count == 3

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_set_render_settings(self, mock_import, mock_resolve_api):
        """Test setting render settings"""
        mock_resolve, mock_project, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        result = remote.set_render_settings(
            format="mp4", codec="H264", resolution=(1920, 1080), frame_rate=30.0
        )

        assert result is True
        mock_project.SetRenderSettings.assert_called_once()

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_start_render(self, mock_import, mock_resolve_api):
        """Test starting render"""
        mock_resolve, mock_project, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        result = remote.start_render()

        assert result is True
        mock_project.AddRenderJob.assert_called_once()
        mock_project.StartRendering.assert_called_once_with("job_123")

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_get_render_progress(self, mock_import, mock_resolve_api):
        """Test getting render progress"""
        mock_resolve, mock_project, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        progress = remote.get_render_progress()

        assert "is_rendering" in progress
        assert "status" in progress
        assert progress["is_rendering"] is False

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_disconnect(self, mock_import, mock_resolve_api):
        """Test disconnecting from Resolve"""
        mock_resolve, _, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        remote = ResolveRemote()
        remote.connect(retry=False)

        assert remote.connected is True

        remote.disconnect()

        assert remote.connected is False
        assert remote.resolve is None
        assert remote.current_project is None

    def test_ensure_connected_raises(self):
        """Test that operations raise error when not connected"""
        remote = ResolveRemote()

        with pytest.raises(ResolveConnectionError):
            remote._ensure_connected()

    @patch("src.resolve.resolve_remote.ResolveRemote._import_resolve_api")
    def test_context_manager(self, mock_import, mock_resolve_api):
        """Test context manager usage"""
        mock_resolve, _, _, _ = mock_resolve_api
        mock_import.return_value = mock_resolve

        with ResolveRemote() as remote:
            assert remote.connected is True

        assert remote.connected is False

    def test_repr(self):
        """Test string representation"""
        remote = ResolveRemote()

        assert "disconnected" in str(remote)

        remote.connected = True
        assert "connected" in str(remote)


class TestResolveClip:
    """Test suite for ResolveClip dataclass"""

    def test_create_clip(self):
        """Test creating ResolveClip"""
        clip = ResolveClip(
            media_path="/path/to/video.mp4",
            start_frame=0,
            end_frame=100,
            track_index=2,
            track_type="video",
            name="Test Clip",
        )

        assert clip.media_path == "/path/to/video.mp4"
        assert clip.start_frame == 0
        assert clip.end_frame == 100
        assert clip.track_index == 2
        assert clip.track_type == "video"
        assert clip.name == "Test Clip"


class TestResolveMarker:
    """Test suite for ResolveMarker dataclass"""

    def test_create_marker(self):
        """Test creating ResolveMarker"""
        marker = ResolveMarker(
            frame=100, color="Blue", name="Test", note="Note", duration=10
        )

        assert marker.frame == 100
        assert marker.color == "Blue"
        assert marker.name == "Test"
        assert marker.note == "Note"
        assert marker.duration == 10


class TestTimelineInfo:
    """Test suite for TimelineInfo dataclass"""

    def test_create_timeline_info(self):
        """Test creating TimelineInfo"""
        info = TimelineInfo(
            name="Test",
            frame_rate=30.0,
            width=1920,
            height=1080,
            duration_frames=3000,
            track_count=3,
        )

        assert info.name == "Test"
        assert info.frame_rate == 30.0
        assert info.width == 1920
        assert info.height == 1080
        assert info.duration_frames == 3000
        assert info.track_count == 3
