"""
Feature flags and configuration for AutoResolve v4.0
Centralized configuration for new smart features
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import os
import logging

logger = logging.getLogger(__name__)


@dataclass
class ResolveConfig:
    """DaVinci Resolve connection configuration"""

    host: str = "127.0.0.1"
    port: int = 9000
    timeout: int = 30
    auto_connect: bool = True
    api_key: Optional[str] = None


@dataclass
class TranscriptConfig:
    """Transcript analysis configuration"""

    # Keywords that indicate important moments
    emphasis_keywords: list = field(
        default_factory=lambda: [
            "important",
            "key point",
            "remember",
            "the thing is",
            "what i mean",
            "listen",
            "crucial",
            "essential",
        ]
    )

    # Filler words to detect
    filler_words: list = field(
        default_factory=lambda: ["um", "uh", "like", "you know", "sort of", "basically"]
    )

    # Minimum confidence for transcript segments
    min_confidence: float = 0.7

    # Minimum segment length to consider (seconds)
    min_segment_length: float = 1.0


@dataclass
class BeatSyncConfig:
    """Music beat detection configuration"""

    # Enable beat detection
    enabled: bool = True

    # Snap tolerance (seconds)
    snap_tolerance: float = 0.15

    # Minimum tempo (BPM)
    min_tempo: float = 60.0

    # Maximum tempo (BPM)
    max_tempo: float = 180.0

    # Hop length for beat detection
    hop_length: int = 512


@dataclass
class FaceFramingConfig:
    """Face detection and framing configuration"""

    # Enable face detection
    enabled: bool = True

    # Minimum face size (% of frame area)
    min_face_size: float = 0.15

    # Ideal face size (% of frame area)
    ideal_face_size: float = 0.25

    # Maximum zoom factor
    max_zoom: float = 2.0

    # Confidence threshold for face detection
    confidence_threshold: float = 0.7

    # Check interval (frames)
    check_interval: int = 30


@dataclass
class ChapterConfig:
    """Chapter generation configuration"""

    # Minimum chapter length (seconds)
    min_chapter_length: float = 30.0

    # Maximum chapter length (seconds)
    max_chapter_length: float = 600.0

    # Topic overlap threshold (0-1)
    topic_overlap_threshold: float = 0.3

    # Auto-generate timestamps for YouTube
    youtube_format: bool = True


@dataclass
class MultiCamConfig:
    """Multi-camera sync configuration"""

    # Sync method: 'audio' or 'timecode'
    sync_method: str = "audio"

    # Audio sample rate for sync
    audio_sample_rate: int = 48000

    # Maximum offset to search (seconds)
    max_offset: float = 60.0

    # Sync accuracy (samples)
    sync_accuracy: int = 100


@dataclass
class FeaturesConfig:
    """Main configuration for all v4.0 features"""

    resolve: ResolveConfig = field(default_factory=ResolveConfig)
    transcript: TranscriptConfig = field(default_factory=TranscriptConfig)
    beat_sync: BeatSyncConfig = field(default_factory=BeatSyncConfig)
    face_framing: FaceFramingConfig = field(default_factory=FaceFramingConfig)
    chapter: ChapterConfig = field(default_factory=ChapterConfig)
    multicam: MultiCamConfig = field(default_factory=MultiCamConfig)

    # Global feature flags
    enable_resolve_control: bool = True
    enable_transcript_analysis: bool = True
    enable_beat_sync: bool = True
    enable_face_framing: bool = True
    enable_chapter_generation: bool = True
    enable_multicam_sync: bool = True

    # Performance settings
    max_parallel_jobs: int = 4
    cache_enabled: bool = True
    verbose_logging: bool = False

    @classmethod
    def from_env(cls) -> "FeaturesConfig":
        """Load configuration from environment variables"""
        config = cls()

        # Resolve config from env
        config.resolve.host = os.getenv("RESOLVE_HOST", config.resolve.host)
        config.resolve.port = int(os.getenv("RESOLVE_PORT", config.resolve.port))
        config.resolve.api_key = os.getenv("RESOLVE_API_KEY")

        # Feature flags from env
        config.enable_resolve_control = (
            os.getenv("ENABLE_RESOLVE_CONTROL", "true").lower() == "true"
        )
        config.enable_beat_sync = os.getenv("ENABLE_BEAT_SYNC", "true").lower() == "true"

        # Performance from env
        config.max_parallel_jobs = int(
            os.getenv("MAX_PARALLEL_JOBS", config.max_parallel_jobs)
        )
        config.verbose_logging = (
            os.getenv("VERBOSE_LOGGING", "false").lower() == "true"
        )

        logger.info(f"Loaded FeaturesConfig from environment: {config}")
        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "resolve": self.resolve.__dict__,
            "transcript": self.transcript.__dict__,
            "beat_sync": self.beat_sync.__dict__,
            "face_framing": self.face_framing.__dict__,
            "chapter": self.chapter.__dict__,
            "multicam": self.multicam.__dict__,
            "enable_resolve_control": self.enable_resolve_control,
            "enable_transcript_analysis": self.enable_transcript_analysis,
            "enable_beat_sync": self.enable_beat_sync,
            "enable_face_framing": self.enable_face_framing,
            "enable_chapter_generation": self.enable_chapter_generation,
            "enable_multicam_sync": self.enable_multicam_sync,
        }


# Global config instance
_config: Optional[FeaturesConfig] = None


def get_config() -> FeaturesConfig:
    """Get global configuration instance"""
    global _config
    if _config is None:
        _config = FeaturesConfig.from_env()
    return _config


def reset_config():
    """Reset global configuration (useful for testing)"""
    global _config
    _config = None
