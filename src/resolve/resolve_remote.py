"""
DaVinci Resolve Remote Control - Professional Integration
Full API control over Resolve via Python scripting API

This module provides enterprise-grade remote control of DaVinci Resolve,
allowing AutoResolve to directly manipulate timelines, clips, and render settings.
"""

import logging
import time
from typing import Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
import sys

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class ResolveClip:
    """Represents a clip in Resolve timeline"""

    media_path: str
    start_frame: int
    end_frame: int
    track_index: int = 1
    track_type: str = "video"  # 'video' or 'audio'
    name: Optional[str] = None


@dataclass
class ResolveMarker:
    """Represents a timeline marker"""

    frame: int
    color: str = "Blue"
    name: str = ""
    note: str = ""
    duration: int = 1


@dataclass
class TimelineInfo:
    """Timeline metadata"""

    name: str
    frame_rate: float
    width: int
    height: int
    duration_frames: int
    track_count: int


class ResolveConnectionError(Exception):
    """Raised when connection to Resolve fails"""

    pass


class ResolveAPIError(Exception):
    """Raised when Resolve API call fails"""

    pass


class ResolveRemote:
    """
    Professional remote control interface for DaVinci Resolve.

    Provides full API access to Resolve for timeline manipulation,
    clip management, marker creation, and render control.

    Example:
        >>> remote = ResolveRemote()
        >>> if remote.connect():
        ...     timeline = remote.create_timeline("My Edit")
        ...     remote.add_clip(timeline, "video.mp4", 0, 100)
    """

    def __init__(self, config=None):
        """
        Initialize Resolve remote control.

        Args:
            config: Optional ResolveConfig instance
        """
        self.config = config or get_config().resolve
        self.resolve = None
        self.project_manager = None
        self.current_project = None
        self.current_timeline = None
        self.connected = False

        # Track connection attempts
        self._connection_attempts = 0
        self._max_attempts = 3

    def connect(self, retry: bool = True) -> bool:
        """
        Connect to running DaVinci Resolve instance.

        Args:
            retry: Whether to retry connection on failure

        Returns:
            True if connection successful, False otherwise

        Raises:
            ResolveConnectionError: If connection fails after retries
        """
        if self.connected:
            logger.debug("Already connected to Resolve")
            return True

        # Import Resolve API (different methods depending on installation)
        try:
            self.resolve = self._import_resolve_api()
        except ImportError as e:
            logger.error(f"Failed to import Resolve API: {e}")
            raise ResolveConnectionError(
                "DaVinci Resolve API not found. "
                "Ensure Resolve is installed and scripting is enabled."
            ) from e

        # Attempt connection
        while self._connection_attempts < self._max_attempts:
            try:
                self._connection_attempts += 1
                logger.info(
                    f"Connecting to Resolve (attempt "
                    f"{self._connection_attempts}/{self._max_attempts})..."
                )

                # Get project manager
                self.project_manager = self.resolve.GetProjectManager()
                if not self.project_manager:
                    raise ResolveAPIError("Failed to get Project Manager")

                # Get or create project
                self.current_project = self.project_manager.GetCurrentProject()
                if not self.current_project:
                    # Create new project
                    self.current_project = self.project_manager.CreateProject("AutoResolve_Project")

                if not self.current_project:
                    raise ResolveAPIError("Failed to get or create project")

                # Success
                self.connected = True
                version = self.get_version()
                logger.info(f"Connected to DaVinci Resolve {version}")
                return True

            except Exception as e:
                logger.warning(f"Connection attempt {self._connection_attempts} failed: {e}")
                if not retry or self._connection_attempts >= self._max_attempts:
                    raise ResolveConnectionError(
                        f"Failed to connect to Resolve after {self._connection_attempts} attempts"
                    ) from e
                time.sleep(2)  # Wait before retry

        return False

    def _import_resolve_api(self):
        """
        Import Resolve API using multiple methods.

        Returns:
            Resolve API module

        Raises:
            ImportError: If API cannot be imported
        """
        # Method 1: Try python_get_resolve (standard)
        try:
            import python_get_resolve as bmd

            return bmd.scriptapp("Resolve")
        except ImportError:
            pass

        # Method 2: Try DaVinciResolveScript (alternative)
        try:
            import DaVinciResolveScript as dvr

            return dvr.scriptapp("Resolve")
        except ImportError:
            pass

        # Method 3: Try system path
        try:
            # Add Resolve script path (macOS)
            resolve_path = Path(
                "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"  # noqa: E501
            )
            if resolve_path.exists():
                sys.path.append(str(resolve_path))
                import DaVinciResolveScript as dvr

                return dvr.scriptapp("Resolve")
        except (ImportError, OSError):
            pass

        raise ImportError(
            "Could not import DaVinci Resolve API. "
            "Ensure Resolve is installed and scripting is enabled in Preferences."
        )

    def disconnect(self):
        """Disconnect from Resolve"""
        if self.connected:
            self.resolve = None
            self.project_manager = None
            self.current_project = None
            self.current_timeline = None
            self.connected = False
            logger.info("Disconnected from Resolve")

    def get_version(self) -> str:
        """
        Get Resolve version.

        Returns:
            Version string (e.g. "18.5.0")
        """
        self._ensure_connected()
        try:
            version = self.resolve.GetVersion()
            return ".".join(map(str, version)) if isinstance(version, list) else str(version)
        except Exception as e:
            logger.warning(f"Failed to get Resolve version: {e}")
            return "unknown"

    def create_timeline(
        self, name: str, frame_rate: float = 30.0, resolution: Tuple[int, int] = (1920, 1080)
    ) -> Any:
        """
        Create a new timeline in current project.

        Args:
            name: Timeline name
            frame_rate: Timeline frame rate (default: 30.0)
            resolution: Timeline resolution as (width, height)

        Returns:
            Timeline object

        Raises:
            ResolveAPIError: If timeline creation fails
        """
        self._ensure_connected()

        try:
            media_pool = self.current_project.GetMediaPool()
            if not media_pool:
                raise ResolveAPIError("Failed to get Media Pool")

            # Create timeline settings
            _ = {  # timeline_settings
                "name": name,
                "frameRate": frame_rate,
                "width": resolution[0],
                "height": resolution[1],
            }

            # Create timeline
            timeline = media_pool.CreateEmptyTimeline(name)
            if not timeline:
                raise ResolveAPIError(f"Failed to create timeline '{name}'")

            # Set timeline settings
            timeline.SetSetting("useRenderSettings", "1")
            timeline.SetSetting("timelineFrameRate", str(frame_rate))
            timeline.SetSetting("timelineResolutionWidth", str(resolution[0]))
            timeline.SetSetting("timelineResolutionHeight", str(resolution[1]))

            self.current_timeline = timeline
            logger.info(
                f"Created timeline '{name}' ({resolution[0]}x{resolution[1]} @ {frame_rate}fps)"
            )
            return timeline

        except Exception as e:
            logger.error(f"Failed to create timeline: {e}")
            raise ResolveAPIError(f"Timeline creation failed: {e}") from e

    def add_clip(self, timeline: Any, clip: ResolveClip) -> bool:
        """
        Add a clip to timeline.

        Args:
            timeline: Timeline object
            clip: ResolveClip specification

        Returns:
            True if successful

        Raises:
            ResolveAPIError: If adding clip fails
        """
        self._ensure_connected()

        try:
            media_pool = self.current_project.GetMediaPool()

            # Import media
            media_items = media_pool.ImportMedia([clip.media_path])
            if not media_items:
                raise ResolveAPIError(f"Failed to import media: {clip.media_path}")

            media_pool_item = media_items[0]

            # Prepare clip data
            clip_data = {
                "mediaPoolItem": media_pool_item,
                "startFrame": clip.start_frame,
                "endFrame": clip.end_frame,
                "trackIndex": clip.track_index,
                "recordFrame": 0,  # Position in timeline
            }

            # Append to timeline
            result = media_pool.AppendToTimeline([clip_data])
            if not result:
                raise ResolveAPIError("Failed to append clip to timeline")

            logger.info(
                f"Added clip '{clip.media_path}' to track {clip.track_index} "
                f"(frames {clip.start_frame}-{clip.end_frame})"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to add clip: {e}")
            raise ResolveAPIError(f"Clip addition failed: {e}") from e

    def add_marker(self, timeline: Any, marker: ResolveMarker) -> bool:
        """
        Add a marker to timeline.

        Args:
            timeline: Timeline object
            marker: ResolveMarker specification

        Returns:
            True if successful
        """
        self._ensure_connected()

        try:
            result = timeline.AddMarker(
                marker.frame,
                marker.color,
                marker.name,
                marker.note,
                marker.duration,
            )

            if result:
                logger.debug(f"Added marker '{marker.name}' at frame {marker.frame}")
            return result

        except Exception as e:
            logger.warning(f"Failed to add marker: {e}")
            return False

    def get_timeline_info(self, timeline: Any = None) -> Optional[TimelineInfo]:
        """
        Get timeline metadata.

        Args:
            timeline: Timeline object (uses current if None)

        Returns:
            TimelineInfo or None if failed
        """
        self._ensure_connected()

        if timeline is None:
            timeline = self.current_timeline

        if not timeline:
            logger.warning("No timeline specified or current timeline set")
            return None

        try:
            return TimelineInfo(
                name=timeline.GetName(),
                frame_rate=float(timeline.GetSetting("timelineFrameRate")),
                width=int(timeline.GetSetting("timelineResolutionWidth")),
                height=int(timeline.GetSetting("timelineResolutionHeight")),
                duration_frames=timeline.GetEndFrame(),
                track_count=timeline.GetTrackCount("video"),
            )
        except Exception as e:
            logger.error(f"Failed to get timeline info: {e}")
            return None

    def set_render_settings(
        self,
        format: str = "mp4",
        codec: str = "H264",
        resolution: Optional[Tuple[int, int]] = None,
        frame_rate: Optional[float] = None,
    ) -> bool:
        """
        Configure render settings.

        Args:
            format: Export format (mp4, mov, etc.)
            codec: Video codec (H264, H265, ProRes, etc.)
            resolution: Output resolution (None = timeline resolution)
            frame_rate: Output frame rate (None = timeline frame rate)

        Returns:
            True if successful
        """
        self._ensure_connected()

        try:
            render_settings = {
                "SelectAllFrames": True,
                "MarkIn": -1,
                "MarkOut": -1,
                "TargetDir": str(Path.home() / "Movies" / "AutoResolve"),
                "CustomName": "AutoResolve_Export",
            }

            # Set format-specific settings
            if format.lower() == "mp4":
                render_settings.update(
                    {
                        "FormatWidth": resolution[0] if resolution else 1920,
                        "FormatHeight": resolution[1] if resolution else 1080,
                        "FrameRate": frame_rate if frame_rate else 30.0,
                    }
                )

            result = self.current_project.SetRenderSettings(render_settings)
            if result:
                logger.info(f"Set render settings: {format} ({codec})")
            return result

        except Exception as e:
            logger.error(f"Failed to set render settings: {e}")
            return False

    def start_render(self) -> bool:
        """
        Start rendering current timeline.

        Returns:
            True if render started successfully
        """
        self._ensure_connected()

        try:
            # Add to render queue
            job_id = self.current_project.AddRenderJob()
            if not job_id:
                raise ResolveAPIError("Failed to add render job")

            # Start rendering
            result = self.current_project.StartRendering(job_id)
            if result:
                logger.info(f"Started render job {job_id}")
            return result

        except Exception as e:
            logger.error(f"Failed to start render: {e}")
            return False

    def get_render_progress(self) -> Dict[str, Any]:
        """
        Get current render progress.

        Returns:
            Dict with render status and progress
        """
        self._ensure_connected()

        try:
            status = self.current_project.GetRenderJobStatus()
            return {
                "is_rendering": self.current_project.IsRenderingInProgress(),
                "status": status,
            }
        except Exception as e:
            logger.warning(f"Failed to get render progress: {e}")
            return {"is_rendering": False, "status": "unknown"}

    def _ensure_connected(self):
        """Ensure connected to Resolve, raise error if not"""
        if not self.connected:
            raise ResolveConnectionError("Not connected to Resolve. Call connect() first.")

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()

    def __repr__(self) -> str:
        status = "connected" if self.connected else "disconnected"
        return f"<ResolveRemote {status}>"
