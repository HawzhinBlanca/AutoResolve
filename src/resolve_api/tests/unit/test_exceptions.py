"""
Unit tests for core exceptions.
"""

import pytest

from src.resolve_api.core.exceptions import (
    APIVersionError,
    ColorError,
    MediaError,
    MediaImportError,
    MediaNotFoundError,
    NodeGraphError,
    ProjectCreationError,
    ProjectError,
    ProjectLoadError,
    ProjectNotFoundError,
    RenderError,
    RenderJobCreationError,
    RenderJobStartError,
    ResolveAPIError,
    ResolveAPINotFoundError,
    ResolveConnectionError,
    ResolveNotRunningError,
    TimelineCreationError,
    TimelineError,
    TimelineNotFoundError,
    UnsupportedFeatureError,
    ValidationError,
)


class TestBaseException:
    """Tests for base exception"""

    def test_resolve_api_error(self):
        """Test base ResolveAPIError"""
        error = ResolveAPIError("test error")
        assert str(error) == "test error"
        assert isinstance(error, Exception)


class TestConnectionExceptions:
    """Tests for connection-related exceptions"""

    def test_resolve_connection_error(self):
        """Test ResolveConnectionError"""
        error = ResolveConnectionError()
        assert "Could not connect" in str(error)

        error = ResolveConnectionError("custom message")
        assert str(error) == "custom message"

    def test_resolve_not_running_error(self):
        """Test ResolveNotRunningError"""
        error = ResolveNotRunningError()
        assert "not running" in str(error)

    def test_resolve_api_not_found_error(self):
        """Test ResolveAPINotFoundError"""
        error = ResolveAPINotFoundError("darwin")
        assert "darwin" in str(error)
        assert "not found" in str(error)


class TestProjectExceptions:
    """Tests for project-related exceptions"""

    def test_project_error(self):
        """Test base ProjectError"""
        error = ProjectError("project error")
        assert str(error) == "project error"

    def test_project_not_found_error(self):
        """Test ProjectNotFoundError"""
        error = ProjectNotFoundError("MyProject")
        assert error.project_name == "MyProject"
        assert "not found" in str(error)
        assert "MyProject" in str(error)

    def test_project_load_error(self):
        """Test ProjectLoadError"""
        error = ProjectLoadError("MyProject")
        assert error.project_name == "MyProject"
        assert "Failed to load" in str(error)

        error = ProjectLoadError("MyProject", "file locked")
        assert "file locked" in str(error)

    def test_project_creation_error(self):
        """Test ProjectCreationError"""
        error = ProjectCreationError("MyProject")
        assert error.project_name == "MyProject"
        assert "Failed to create" in str(error)

        error = ProjectCreationError("MyProject", "disk full")
        assert "disk full" in str(error)


class TestTimelineExceptions:
    """Tests for timeline-related exceptions"""

    def test_timeline_error(self):
        """Test base TimelineError"""
        error = TimelineError("timeline error")
        assert str(error) == "timeline error"

    def test_timeline_not_found_error(self):
        """Test TimelineNotFoundError"""
        error = TimelineNotFoundError("Timeline 1")
        assert error.timeline_name == "Timeline 1"
        assert "not found" in str(error)

    def test_timeline_creation_error(self):
        """Test TimelineCreationError"""
        error = TimelineCreationError("Timeline 1")
        assert error.timeline_name == "Timeline 1"
        assert "Failed to create" in str(error)

        error = TimelineCreationError("Timeline 1", "invalid settings")
        assert "invalid settings" in str(error)


class TestMediaExceptions:
    """Tests for media-related exceptions"""

    def test_media_error(self):
        """Test base MediaError"""
        error = MediaError("media error")
        assert str(error) == "media error"

    def test_media_import_error(self):
        """Test MediaImportError"""
        error = MediaImportError("/path/to/video.mp4")
        assert error.file_path == "/path/to/video.mp4"
        assert "Failed to import" in str(error)

        error = MediaImportError("/path/to/video.mp4", "unsupported format")
        assert "unsupported format" in str(error)

    def test_media_not_found_error(self):
        """Test MediaNotFoundError"""
        error = MediaNotFoundError("video.mp4")
        assert error.identifier == "video.mp4"
        assert "not found" in str(error)


class TestRenderExceptions:
    """Tests for render-related exceptions"""

    def test_render_error(self):
        """Test base RenderError"""
        error = RenderError("render error")
        assert str(error) == "render error"

    def test_render_job_creation_error(self):
        """Test RenderJobCreationError"""
        error = RenderJobCreationError()
        assert "Failed to create render job" in str(error)

        error = RenderJobCreationError("invalid codec")
        assert "invalid codec" in str(error)

    def test_render_job_start_error(self):
        """Test RenderJobStartError"""
        error = RenderJobStartError("job_123")
        assert error.job_id == "job_123"
        assert "Failed to start" in str(error)

        error = RenderJobStartError("job_123", "insufficient disk space")
        assert "insufficient disk space" in str(error)


class TestColorExceptions:
    """Tests for color-related exceptions"""

    def test_color_error(self):
        """Test base ColorError"""
        error = ColorError("color error")
        assert str(error) == "color error"

    def test_node_graph_error(self):
        """Test NodeGraphError"""
        error = NodeGraphError("SetLUT")
        assert error.operation == "SetLUT"
        assert "failed" in str(error)

        error = NodeGraphError("SetLUT", "invalid LUT file")
        assert "invalid LUT file" in str(error)


class TestValidationException:
    """Tests for ValidationError"""

    def test_validation_error(self):
        """Test ValidationError"""
        error = ValidationError("framerate", "invalid", "must be numeric")
        assert error.field == "framerate"
        assert error.value == "invalid"
        assert error.constraint == "must be numeric"
        assert "framerate" in str(error)
        assert "must be numeric" in str(error)


class TestFeatureExceptions:
    """Tests for feature-related exceptions"""

    def test_unsupported_feature_error(self):
        """Test UnsupportedFeatureError"""
        error = UnsupportedFeatureError("Magic Mask")
        assert error.feature == "Magic Mask"
        assert "not supported" in str(error)

        error = UnsupportedFeatureError("Magic Mask", "20.0.0")
        assert error.min_version == "20.0.0"
        assert "20.0.0" in str(error)

    def test_api_version_error(self):
        """Test APIVersionError"""
        error = APIVersionError("18.0.0", "20.0.0")
        assert error.current_version == "18.0.0"
        assert error.required_version == "20.0.0"
        assert "18.0.0" in str(error)
        assert "20.0.0" in str(error)


class TestExceptionHierarchy:
    """Tests for exception inheritance"""

    def test_all_inherit_from_base(self):
        """Test that all exceptions inherit from ResolveAPIError"""
        exceptions = [
            ResolveConnectionError(),
            ProjectNotFoundError("test"),
            TimelineCreationError("test"),
            MediaImportError("/path"),
            RenderJobCreationError(),
            NodeGraphError("op"),
            ValidationError("field", "val", "constraint"),
            UnsupportedFeatureError("feature"),
        ]

        for exc in exceptions:
            assert isinstance(exc, ResolveAPIError)
            assert isinstance(exc, Exception)

    def test_category_inheritance(self):
        """Test category-specific inheritance"""
        # Project exceptions
        assert isinstance(ProjectNotFoundError("test"), ProjectError)
        assert isinstance(ProjectLoadError("test"), ProjectError)

        # Timeline exceptions
        assert isinstance(TimelineNotFoundError("test"), TimelineError)
        assert isinstance(TimelineCreationError("test"), TimelineError)

        # Media exceptions
        assert isinstance(MediaImportError("/path"), MediaError)
        assert isinstance(MediaNotFoundError("id"), MediaError)

        # Render exceptions
        assert isinstance(RenderJobCreationError(), RenderError)
        assert isinstance(RenderJobStartError("id"), RenderError)

        # Color exceptions
        assert isinstance(NodeGraphError("op"), ColorError)
