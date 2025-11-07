"""
Type definitions for DaVinci Resolve API.

This module provides type hints, TypedDicts, and Enums for working with the
DaVinci Resolve API in a type-safe manner.
"""

from enum import Enum
from typing import Any, Optional, TypedDict, Union

# ============================================================================
# Enums
# ============================================================================


class ResolvePageType(str, Enum):
    """DaVinci Resolve page types."""

    MEDIA = "media"
    CUT = "cut"
    EDIT = "edit"
    FUSION = "fusion"
    COLOR = "color"
    FAIRLIGHT = "fairlight"
    DELIVER = "deliver"


class TrackType(str, Enum):
    """Timeline track types."""

    VIDEO = "video"
    AUDIO = "audio"
    SUBTITLE = "subtitle"


class ExportFormat(str, Enum):
    """Export format types."""

    AAF = "AAF"
    EDL = "EDL"
    FCPXML = "FCPXML"
    OTIO = "OTIO"
    DRT = "DRT"  # DaVinci Resolve Timeline


class RenderFormat(str, Enum):
    """Render format types."""

    MP4 = "mp4"
    MOV = "mov"
    AVI = "avi"
    MXF = "mxf"
    WAV = "wav"


class RenderCodec(str, Enum):
    """Render codec types."""

    H264 = "H.264"
    H265 = "H.265"
    PRORES = "ProRes"
    DNXHD = "DNxHD"
    DNXHR = "DNxHR"


class RenderQuality(str, Enum):
    """Render quality presets."""

    AUTOMATIC = "Automatic"
    BEST = "Best"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class MarkerColor(str, Enum):
    """Marker color types."""

    BLUE = "Blue"
    CYAN = "Cyan"
    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"
    PINK = "Pink"
    PURPLE = "Purple"
    FUCHSIA = "Fuchsia"
    ROSE = "Rose"
    LAVENDER = "Lavender"
    SKY = "Sky"
    MINT = "Mint"
    LEMON = "Lemon"
    SAND = "Sand"
    COCOA = "Cocoa"
    CREAM = "Cream"


class MagicMaskMode(str, Enum):
    """Magic Mask modes for object tracking."""

    OBJECT = "Object"
    PERSON = "Person"


class SmartReframeStyle(str, Enum):
    """Smart Reframe analysis styles."""

    AUTO = "Auto"
    SLOWER = "Slower"
    FASTER = "Faster"


class AudioChannelFormat(str, Enum):
    """Audio channel format types."""

    MONO = "mono"
    STEREO = "stereo"
    SURROUND_5_1 = "5.1"
    SURROUND_7_1 = "7.1"


# ============================================================================
# TypedDicts - Project & Timeline
# ============================================================================


class ProjectSettings(TypedDict, total=False):
    """Project settings dictionary."""

    timelineResolutionWidth: int
    timelineResolutionHeight: int
    timelineFrameRate: str  # e.g., "24", "25", "30", "60"
    videoBitDepth: str  # e.g., "8", "10", "16"
    videoMonitoring: str
    audioSampleRate: str  # e.g., "48000", "96000"
    audioBitDepth: str  # e.g., "16", "24"
    timelinePlaybackFrameRate: str


class TimelineSettings(TypedDict, total=False):
    """Timeline creation settings."""

    name: str
    startTC: str  # Timecode string, e.g., "01:00:00:00"


class ClipInfo(TypedDict, total=False):
    """Clip information for timeline operations."""

    mediaPoolItem: Any  # MediaPoolItem object
    startFrame: int
    endFrame: int
    mediaType: int  # 1=Video, 2=Audio
    trackIndex: int
    recordFrame: int


# ============================================================================
# TypedDicts - Media & Import
# ============================================================================


class MediaImportOptions(TypedDict, total=False):
    """Options for media import."""

    subFolder: str
    automaticImport: bool


class MediaPoolItemProperties(TypedDict, total=False):
    """Properties of a media pool item."""

    clipName: str
    clipColor: str
    startTC: str
    endTC: str
    duration: int
    fps: float
    width: int
    height: int
    pixelAspectRatio: str
    audioChannels: int
    audioSampleRate: int


# ============================================================================
# TypedDicts - Rendering
# ============================================================================


class RenderSettings(TypedDict, total=False):
    """Render settings dictionary."""

    SelectAllFrames: bool
    MarkIn: int
    MarkOut: int
    TargetDir: str
    CustomName: str
    UniqueFilenameStyle: int  # 0=prefix, 1=suffix
    ExportVideo: bool
    ExportAudio: bool
    FormatWidth: int
    FormatHeight: int
    FrameRate: str
    PixelAspectRatio: str
    VideoQuality: str
    AudioCodec: str
    AudioBitDepth: int
    AudioSampleRate: int
    VideoCodec: str
    VideoFormat: str  # e.g., "mp4", "mov"
    EncodingProfile: str


class RenderJobStatus(TypedDict):
    """Render job status information."""

    JobStatus: str  # "Ready", "Rendering", "Complete", "Failed", "Cancelled"
    CompletionPercentage: int
    TimeTakenToRenderInMs: int
    EstimatedTimeRemainingInMs: int
    ErrorMessage: Optional[str]


# ============================================================================
# TypedDicts - Color Grading
# ============================================================================


class CDLValues(TypedDict):
    """ASC CDL (Color Decision List) values."""

    slope: tuple[float, float, float]  # RGB slope
    offset: tuple[float, float, float]  # RGB offset
    power: tuple[float, float, float]  # RGB power
    saturation: float


class NodeSettings(TypedDict, total=False):
    """Color node settings."""

    nodeLabel: str
    nodeEnabled: bool


# ============================================================================
# TypedDicts - Markers
# ============================================================================


class MarkerData(TypedDict, total=False):
    """Marker data dictionary."""

    color: str
    name: str
    note: str
    duration: int
    customData: str


# ============================================================================
# TypedDicts - Subtitles
# ============================================================================


class SubtitleSettings(TypedDict, total=False):
    """Settings for subtitle generation."""

    languageCode: str  # e.g., "en", "es", "fr"
    captionPreset: str
    charactersPerLine: int
    linesPerCaption: int
    gapBetweenCaptions: int  # frames


# ============================================================================
# TypedDicts - Gallery & Stills
# ============================================================================


class StillAlbumInfo(TypedDict):
    """Still album information."""

    albumName: str
    stillCount: int


# ============================================================================
# TypedDicts - Metadata
# ============================================================================


class TimelineItemMetadata(TypedDict, total=False):
    """Metadata for timeline items."""

    clipName: str
    clipColor: str
    startTC: str
    endTC: str
    duration: int
    sourceClipName: str
    goodTake: bool
    comments: str
    keywords: str
    shot: str
    scene: str
    take: str


# ============================================================================
# Common Types
# ============================================================================

# Timecode can be string or frame number
Timecode = Union[str, int]

# RGB color tuple
RGBColor = tuple[float, float, float]

# RGBA color tuple
RGBAColor = tuple[float, float, float, float]

# Resolution tuple
Resolution = tuple[int, int]

# Frame rate as string or float
FrameRate = Union[str, float]

# Type for any Resolve API object
ResolveObject = Any
