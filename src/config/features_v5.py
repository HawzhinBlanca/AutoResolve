"""
AutoResolve V5.0 Configuration System
Centralized configuration for all V5 features
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class AutoCaptionConfig:
    """Auto Caption Generator Configuration"""

    enabled: bool = True
    default_language: str = "English"
    caption_preset: str = "Netflix"
    characters_per_line: int = 42
    line_break: str = "Smart"
    animation_style: str = "WordByWord"


@dataclass
class FairlightConfig:
    """Fairlight Audio Automation Configuration"""

    enabled: bool = True
    default_preset: str = "YouTube"
    voice_isolation: bool = True
    loudness_target: float = -14.0  # LUFS
    auto_ducking: bool = True
    normalize: bool = True


@dataclass
class SmartReframeConfig:
    """Smart Reframe Configuration"""

    enabled: bool = True
    target_aspect_ratios: List[str] = field(default_factory=lambda: ["16:9", "9:16", "1:1", "4:5"])
    face_tracking: bool = True
    speaker_detection: bool = True
    safe_zone_percent: float = 0.1


@dataclass
class TextBasedEditorConfig:
    """Text-Based Editor Configuration"""

    enabled: bool = True
    match_threshold: float = 0.85
    select_best_takes: bool = True
    auto_trim_silence: bool = True


@dataclass
class ColorGradingConfig:
    """Color Grading Configuration"""

    enabled: bool = True
    auto_match: bool = True
    default_preset: str = "Cinematic"
    skin_tone_protection: bool = True


@dataclass
class ExportQueueConfig:
    """Export Queue Manager Configuration"""

    enabled: bool = True
    platforms: Dict[str, Dict] = field(
        default_factory=lambda: {
            "youtube": {"format": "mp4", "codec": "h264", "quality": "high"},
            "instagram": {"format": "mp4", "codec": "h264", "aspect": "1:1"},
            "tiktok": {"format": "mp4", "codec": "h264", "aspect": "9:16"},
            "twitter": {"format": "mp4", "codec": "h264", "max_duration": 140},
        }
    )


@dataclass
class QualityAnalyzerConfig:
    """Quality Analyzer Configuration"""

    enabled: bool = True
    min_score: float = 80.0
    check_audio: bool = True
    check_video: bool = True
    check_compliance: bool = True


@dataclass
class V5Configuration:
    """Complete V5.0 Configuration"""

    auto_caption: AutoCaptionConfig = field(default_factory=AutoCaptionConfig)
    fairlight: FairlightConfig = field(default_factory=FairlightConfig)
    smart_reframe: SmartReframeConfig = field(default_factory=SmartReframeConfig)
    text_editor: TextBasedEditorConfig = field(default_factory=TextBasedEditorConfig)
    color_grading: ColorGradingConfig = field(default_factory=ColorGradingConfig)
    export_queue: ExportQueueConfig = field(default_factory=ExportQueueConfig)
    quality_analyzer: QualityAnalyzerConfig = field(default_factory=QualityAnalyzerConfig)


def get_v5_config() -> V5Configuration:
    """Get V5.0 configuration"""
    return V5Configuration()
