"""
Custom exceptions for DaVinci Resolve API integration.

This module provides a hierarchy of exceptions for handling various error
conditions when working with the DaVinci Resolve API.
"""


class ResolveAPIError(Exception):
    """Base exception for all Resolve API errors."""

    pass


class ResolveConnectionError(ResolveAPIError):
    """Raised when connection to DaVinci Resolve fails."""

    def __init__(self, message: str = "Could not connect to DaVinci Resolve"):
        self.message = message
        super().__init__(self.message)


class ResolveNotRunningError(ResolveConnectionError):
    """Raised when DaVinci Resolve is not running."""

    def __init__(self):
        super().__init__("DaVinci Resolve is not running. Please start Resolve and try again.")


class ResolveAPINotFoundError(ResolveConnectionError):
    """Raised when DaVinci Resolve API module cannot be found."""

    def __init__(self, platform: str):
        super().__init__(
            f"DaVinci Resolve API module not found for platform: {platform}. "
            f"Please ensure DaVinci Resolve is installed correctly."
        )


class ProjectError(ResolveAPIError):
    """Base exception for project-related errors."""

    pass


class ProjectNotFoundError(ProjectError):
    """Raised when a project cannot be found."""

    def __init__(self, project_name: str):
        self.project_name = project_name
        super().__init__(f"Project not found: {project_name}")


class ProjectLoadError(ProjectError):
    """Raised when a project fails to load."""

    def __init__(self, project_name: str, reason: str = ""):
        self.project_name = project_name
        self.reason = reason
        msg = f"Failed to load project: {project_name}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class ProjectCreationError(ProjectError):
    """Raised when project creation fails."""

    def __init__(self, project_name: str, reason: str = ""):
        self.project_name = project_name
        self.reason = reason
        msg = f"Failed to create project: {project_name}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class TimelineError(ResolveAPIError):
    """Base exception for timeline-related errors."""

    pass


class TimelineNotFoundError(TimelineError):
    """Raised when a timeline cannot be found."""

    def __init__(self, timeline_name: str):
        self.timeline_name = timeline_name
        super().__init__(f"Timeline not found: {timeline_name}")


class TimelineCreationError(TimelineError):
    """Raised when timeline creation fails."""

    def __init__(self, timeline_name: str, reason: str = ""):
        self.timeline_name = timeline_name
        self.reason = reason
        msg = f"Failed to create timeline: {timeline_name}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class MediaError(ResolveAPIError):
    """Base exception for media-related errors."""

    pass


class MediaImportError(MediaError):
    """Raised when media import fails."""

    def __init__(self, file_path: str, reason: str = ""):
        self.file_path = file_path
        self.reason = reason
        msg = f"Failed to import media: {file_path}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class MediaNotFoundError(MediaError):
    """Raised when media cannot be found in the media pool."""

    def __init__(self, identifier: str):
        self.identifier = identifier
        super().__init__(f"Media not found: {identifier}")


class RenderError(ResolveAPIError):
    """Base exception for render-related errors."""

    pass


class RenderJobCreationError(RenderError):
    """Raised when render job creation fails."""

    def __init__(self, reason: str = ""):
        self.reason = reason
        msg = "Failed to create render job"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class RenderJobStartError(RenderError):
    """Raised when starting a render job fails."""

    def __init__(self, job_id: str, reason: str = ""):
        self.job_id = job_id
        self.reason = reason
        msg = f"Failed to start render job: {job_id}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class ColorError(ResolveAPIError):
    """Base exception for color grading errors."""

    pass


class NodeGraphError(ColorError):
    """Raised when node graph operations fail."""

    def __init__(self, operation: str, reason: str = ""):
        self.operation = operation
        self.reason = reason
        msg = f"Node graph operation failed: {operation}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class ValidationError(ResolveAPIError):
    """Raised when input validation fails."""

    def __init__(self, field: str, value: any, constraint: str):
        self.field = field
        self.value = value
        self.constraint = constraint
        super().__init__(f"Validation failed for '{field}': {constraint} (got: {value})")


class UnsupportedFeatureError(ResolveAPIError):
    """Raised when attempting to use an unsupported API feature."""

    def __init__(self, feature: str, min_version: str = None):
        self.feature = feature
        self.min_version = min_version
        msg = f"Feature not supported: {feature}"
        if min_version:
            msg += f" (requires Resolve {min_version} or higher)"
        super().__init__(msg)


class APIVersionError(ResolveAPIError):
    """Raised when API version is incompatible."""

    def __init__(self, current_version: str, required_version: str):
        self.current_version = current_version
        self.required_version = required_version
        super().__init__(
            f"API version mismatch: current {current_version}, " f"required {required_version}"
        )
