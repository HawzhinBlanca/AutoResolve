#!/usr/bin/env python3
"""
DaVinci Resolve API Integration - MCP Engine Facade (v4.0.0)
Delegates all operations to davinci-resolve-mcp via ResolveMCPClient.
"""

import logging
import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Resolve Scripting Module (optional fallback)
RESOLVE_SCRIPT_API = (
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
)
RESOLVE_SCRIPT_LIB = os.path.join(RESOLVE_SCRIPT_API, "Modules")

if os.path.exists(RESOLVE_SCRIPT_LIB):
    sys.path.insert(0, RESOLVE_SCRIPT_LIB)
    try:
        import DaVinciResolveScript as dvr_script
    except ImportError:
        dvr_script = None
else:
    dvr_script = None


class ResolveTrackType(Enum):
    """Track types in DaVinci Resolve"""

    VIDEO = "video"
    AUDIO = "audio"
    SUBTITLE = "subtitle"


class ResolveRenderFormat(Enum):
    """Export formats supported by Resolve"""

    H264 = "H.264"
    H265 = "H.265"
    PRORES = "ProRes"
    DNXHD = "DNxHD"
    DNXHR = "DNxHR"
    EXR = "EXR"
    DPX = "DPX"
    TIFF = "TIFF"


@dataclass
class ResolveClip:
    """Represents a clip in Resolve timeline"""

    name: str
    start_frame: int
    end_frame: int
    duration: int
    track_index: int
    media_pool_item: Any = None
    in_point: int = 0
    out_point: int = 0
    speed: float = 1.0


@dataclass
class ResolveMarker:
    """Timeline marker in Resolve"""

    frame: int
    name: str
    note: str = ""
    color: str = "Blue"
    duration: int = 1


@dataclass
class ResolveRenderSettings:
    """Render job settings"""

    format: ResolveRenderFormat = ResolveRenderFormat.H264
    codec: str = "H.264"
    resolution: Tuple[int, int] = (1920, 1080)
    framerate: float = 30.0
    bitrate: int = 20000
    audio_codec: str = "AAC"
    audio_bitrate: int = 320
    output_path: str = ""
    preset: Optional[str] = None


class ResolveScriptingError(Exception):
    """Raised when Resolve scripting execution fails"""

    pass


class DaVinciResolveAPI:
    """
    DaVinci Resolve API facade powered by ResolveMCPClient.
    Provides complete backward compatibility for existing callers.
    """

    def __init__(self):
        self.resolve = None
        self.project_manager = None
        self.current_project = None
        self.media_storage = None
        self.media_pool = None
        self.current_timeline = None
        self.mcp_client = None

        self.connect()

    def connect(self) -> bool:
        """Connect to DaVinci Resolve via direct API or MCP client."""
        if dvr_script:
            try:
                self.resolve = dvr_script.scriptapp("Resolve")
                if self.resolve:
                    self.project_manager = self.resolve.GetProjectManager()
                    self.media_storage = self.resolve.GetMediaStorage()
                    self.current_project = self.project_manager.GetCurrentProject()
                    if self.current_project:
                        self.media_pool = self.current_project.GetMediaPool()
                        self.current_timeline = self.current_project.GetCurrentTimeline()
                    logger.info("Connected to DaVinci Resolve via direct API")
                    return True
            except Exception as e:
                logger.debug(f"Direct Resolve API connect bypassed: {e}")

        try:
            from src.ops.resolve_mcp_client import get_resolve_mcp_client
            client = get_resolve_mcp_client()
            if client and client.is_running and client.is_resolve_running():
                self.mcp_client = client
                logger.info("Connected to DaVinci Resolve via MCP client")
                return True
        except Exception as e:
            logger.debug(f"MCP Resolve API connect bypassed: {e}")

        return False

    def is_connected(self) -> bool:
        """Check if connected to Resolve."""
        if self.resolve is not None:
            return True
        if self.mcp_client and self.mcp_client.is_running:
            return self.mcp_client.is_resolve_running()
        return False

    def create_project(self, project_name: str) -> bool:
        """Create or open project."""
        if self.mcp_client and self.mcp_client.is_running:
            try:
                self.mcp_client.create_project(project_name)
                return True
            except Exception as e:
                logger.error(f"MCP create_project failed: {e}")

        if self.project_manager:
            try:
                proj = self.project_manager.LoadProject(project_name)
                if not proj:
                    proj = self.project_manager.CreateProject(project_name)
                self.current_project = proj
                return proj is not None
            except Exception as e:
                logger.error(f"Direct API create_project failed: {e}")

        return False

    def import_media(self, file_paths: List[str]) -> List[Any]:
        """Import media files."""
        if self.mcp_client and self.mcp_client.is_running:
            try:
                result = self.mcp_client.import_media(file_paths)
                return result if isinstance(result, list) else [result]
            except Exception as e:
                logger.error(f"MCP import_media failed: {e}")

        if self.media_pool:
            return self.media_pool.ImportMedia(file_paths) or []

        return []

    def create_timeline(self, timeline_name: str) -> bool:
        """Create empty timeline."""
        if self.mcp_client and self.mcp_client.is_running:
            try:
                self.mcp_client.create_timeline(timeline_name)
                return True
            except Exception as e:
                logger.error(f"MCP create_timeline failed: {e}")

        if self.media_pool:
            tl = self.media_pool.CreateEmptyTimeline(timeline_name)
            if tl:
                self.current_timeline = tl
                return True

        return False

    def export_timeline(self, file_path: str, export_format: str = "fcpxml") -> bool:
        """Export timeline."""
        if self.mcp_client and self.mcp_client.is_running:
            try:
                self.mcp_client.export_timeline(file_path, export_format)
                return True
            except Exception as e:
                logger.error(f"MCP export_timeline failed: {e}")

        return False
