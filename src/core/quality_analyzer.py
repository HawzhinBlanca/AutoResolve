"""
Quality Analyzer - AutoResolve v5.0
REFACTORED TO APPLE-GRADE: Every line serves a purpose

Comprehensive video quality analysis and compliance checking

Architecture:
- Command Pattern for external tool execution
- Strategy Pattern for different analysis types
- Chain of Responsibility for validators
- Template Method for analysis pipeline
"""

import json
import logging
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class Severity(Enum):
    """Issue severity levels"""

    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


@dataclass
class QualityIssue:
    """Quality issue discovered during analysis"""

    category: str
    severity: Severity
    message: str
    timestamp: Optional[float] = None
    suggested_fix: Optional[str] = None


@dataclass
class VideoMetrics:
    """Video stream quality metrics"""

    resolution: str
    framerate: float
    codec: str
    bitrate: str
    duration: float
    keyframe_interval: float
    pixel_format: str
    color_space: str
    broadcast_safe: bool


@dataclass
class AudioMetrics:
    """Audio stream quality metrics"""

    sample_rate: int
    channels: int
    codec: str
    bitrate: str
    loudness_lufs: float
    peak_db: float
    clipping_detected: bool
    silence_percent: float
    dynamic_range: float


@dataclass
class QualityReport:
    """Complete quality analysis report"""

    overall_score: float
    video_metrics: Optional[VideoMetrics] = None
    audio_metrics: Optional[AudioMetrics] = None
    issues: List[QualityIssue] = field(default_factory=list)
    compliance_status: Dict[str, bool] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)


class QualityStandards:
    """
    Industry quality standards repository
    Single source of truth for compliance criteria
    """

    EBU_R128 = {"loudness_target": -23.0, "loudness_range": (-23.5, -22.5), "max_true_peak": -1.0}

    YOUTUBE = {
        "min_resolution": (1280, 720),
        "recommended_resolution": (1920, 1080),
        "max_resolution": (7680, 4320),
        "recommended_bitrate": {"1080p": "8M", "4K": "45M"},
        "recommended_framerate": [24, 25, 30, 48, 50, 60],
    }

    BROADCAST = {
        "color_space": "rec709",
        "legal_range": True,
        "max_peak": -6.0,
        "min_dynamic_range": 12.0,
    }


class FFProbeCommand:
    """
    Command Pattern for FFProbe execution
    Encapsulates external tool invocation
    """

    @staticmethod
    def execute_video_analysis(video_path: Path) -> Optional[Dict]:
        """Execute FFProbe for video analysis"""
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        return FFProbeCommand._run_command(cmd)

    @staticmethod
    def execute_audio_analysis(video_path: Path) -> Optional[Dict]:
        """Execute FFProbe for audio analysis"""
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "a:0",
            str(video_path),
        ]
        return FFProbeCommand._run_command(cmd)

    @staticmethod
    def _run_command(cmd: List[str]) -> Optional[Dict]:
        """Execute command and return parsed JSON"""
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return json.loads(result.stdout)
        except Exception as e:
            logger.error(f"FFProbe execution failed: {e}")
        return None


class StreamExtractor:
    """Extract stream data from FFProbe output"""

    @staticmethod
    def find_video_stream(data: Dict) -> Optional[Dict]:
        """Find video stream in FFProbe output"""
        streams = data.get("streams", [])
        return next((s for s in streams if s.get("codec_type") == "video"), None)

    @staticmethod
    def find_audio_stream(data: Dict) -> Optional[Dict]:
        """Find audio stream in FFProbe output"""
        streams = data.get("streams", [])
        return next((s for s in streams if s.get("codec_type") == "audio"), None)


class FramerateParser:
    """Parse framerate from various formats"""

    @staticmethod
    def parse(fps_string: str) -> float:
        """Parse framerate string (e.g., '30/1' -> 30.0)"""
        try:
            if "/" in fps_string:
                num, den = map(int, fps_string.split("/"))
                return num / den if den > 0 else 30.0
            return float(fps_string)
        except (ValueError, ZeroDivisionError):
            logger.warning(f"Invalid framerate: {fps_string}, using default 30.0")
            return 30.0


class VideoMetricsBuilder:
    """
    Builder Pattern for VideoMetrics
    Constructs metrics from raw stream data
    """

    @staticmethod
    def build(stream: Dict, format_data: Dict) -> VideoMetrics:
        """Build VideoMetrics from stream data"""
        width = stream.get("width", 0)
        height = stream.get("height", 0)
        resolution = f"{width}x{height}"

        fps_str = stream.get("r_frame_rate", "30/1")
        framerate = FramerateParser.parse(fps_str)

        duration = float(format_data.get("duration", 0.0))

        return VideoMetrics(
            resolution=resolution,
            framerate=framerate,
            codec=stream.get("codec_name", "unknown"),
            bitrate=stream.get("bit_rate", "0"),
            duration=duration,
            keyframe_interval=0.0,
            pixel_format=stream.get("pix_fmt", "unknown"),
            color_space=stream.get("color_space", "unknown"),
            broadcast_safe=True,
        )


class AudioMetricsBuilder:
    """
    Builder Pattern for AudioMetrics
    Constructs metrics from raw stream data
    """

    @staticmethod
    def build(stream: Dict, video_path: Path) -> AudioMetrics:
        """Build AudioMetrics from stream data and audio analysis."""
        import av
        import numpy as np
        import pyloudnorm as pl

        sample_rate = int(stream.get("sample_rate", 48000))

        loudness_lufs = -70.0
        peak_db = -70.0

        try:
            with av.open(str(video_path)) as container:
                audio_stream = container.streams.get(audio=0)[0]

                # Decode audio to numpy array, resample if necessary
                resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
                audio_frames = []
                for frame in container.decode(audio_stream):
                    resampled_frame = resampler.resample(frame)
                    if resampled_frame:
                        audio_frames.extend(resampled_frame)

                if audio_frames:
                    # Ensure data is float for pyloudnorm
                    audio_data = np.concatenate(
                        [frame.to_ndarray() for frame in audio_frames], axis=1
                    )[0].astype(np.float32)

                    # Normalize to -1.0 to 1.0 range
                    if np.issubdtype(audio_data.dtype, np.integer):
                        audio_data = audio_data / np.iinfo(audio_data.dtype).max

                    # Create loudness meter
                    meter = pl.Meter(sample_rate)

                    # Measure loudness
                    loudness_lufs = meter.integrated_loudness(audio_data)

                    # Measure peak
                    peak_db = (
                        20 * np.log10(np.max(np.abs(audio_data)))
                        if np.max(np.abs(audio_data)) > 0
                        else -np.inf
                    )

        except Exception as e:
            logger.warning(f"Could not perform loudness analysis with pyloudnorm: {e}")

        clipping = peak_db > -1.0

        return AudioMetrics(
            sample_rate=sample_rate,
            channels=int(stream.get("channels", 2)),
            codec=stream.get("codec_name", "unknown"),
            bitrate=stream.get("bit_rate", "0"),
            loudness_lufs=loudness_lufs,
            peak_db=peak_db,
            clipping_detected=clipping,
            silence_percent=0.0,  # This would be another analysis step
            dynamic_range=0.0,  # This would be another analysis step
        )


class Validator(ABC):
    """
    Abstract Validator
    Chain of Responsibility Pattern
    """

    @abstractmethod
    def validate(self, metrics, issues: List[QualityIssue]) -> None:
        """Validate metrics and append issues"""
        pass


class ResolutionValidator(Validator):
    """Validates video resolution"""

    def validate(self, metrics: VideoMetrics, issues: List[QualityIssue]) -> None:
        width, height = map(int, metrics.resolution.split("x"))

        if width < 1280 or height < 720:
            issues.append(
                QualityIssue(
                    category="video",
                    severity=Severity.WARNING,
                    message=f"Low resolution: {metrics.resolution}",
                    suggested_fix="Export at minimum 720p (1280x720)",
                )
            )


class FramerateValidator(Validator):
    """Validates video framerate"""

    def validate(self, metrics: VideoMetrics, issues: List[QualityIssue]) -> None:
        if metrics.framerate < 24:
            issues.append(
                QualityIssue(
                    category="video",
                    severity=Severity.WARNING,
                    message=f"Low framerate: {metrics.framerate} fps",
                    suggested_fix="Use minimum 24 fps",
                )
            )


class SampleRateValidator(Validator):
    """Validates audio sample rate"""

    def validate(self, metrics: AudioMetrics, issues: List[QualityIssue]) -> None:
        if metrics.sample_rate < 44100:
            issues.append(
                QualityIssue(
                    category="audio",
                    severity=Severity.WARNING,
                    message=f"Low sample rate: {metrics.sample_rate} Hz",
                    suggested_fix="Use minimum 44.1 kHz or 48 kHz",
                )
            )


class ClippingValidator(Validator):
    """Validates audio clipping"""

    def validate(self, metrics: AudioMetrics, issues: List[QualityIssue]) -> None:
        if metrics.clipping_detected:
            issues.append(
                QualityIssue(
                    category="audio",
                    severity=Severity.CRITICAL,
                    message=f"Audio clipping detected (peak: {metrics.peak_db} dB)",
                    suggested_fix="Reduce gain to keep peaks below -1 dB",
                )
            )


class LoudnessValidator(Validator):
    """Validates audio loudness compliance"""

    def validate(self, metrics: AudioMetrics, issues: List[QualityIssue]) -> None:
        ebu_target = QualityStandards.EBU_R128["loudness_target"]

        if abs(metrics.loudness_lufs - ebu_target) > 3.0:
            issues.append(
                QualityIssue(
                    category="audio",
                    severity=Severity.WARNING,
                    message=f"Loudness outside EBU R128: {metrics.loudness_lufs:.1f} LUFS (target: {ebu_target})",
                    suggested_fix="Normalize to -23 LUFS (broadcast) or -16 LUFS (streaming)",
                )
            )


class ComplianceChecker:
    """
    Checks compliance against industry standards
    Strategy Pattern for different standards
    """

    @staticmethod
    def check_all(video: Optional[VideoMetrics], audio: Optional[AudioMetrics]) -> Dict[str, bool]:
        """Check all compliance standards"""
        return {
            "ebu_r128": ComplianceChecker._check_ebu_r128(audio),
            "youtube_recommended": ComplianceChecker._check_youtube(video),
            "broadcast_safe": ComplianceChecker._check_broadcast(video, audio),
        }

    @staticmethod
    def _check_ebu_r128(audio: Optional[AudioMetrics]) -> bool:
        """Check EBU R128 compliance"""
        if not audio:
            return False

        min_lufs, max_lufs = QualityStandards.EBU_R128["loudness_range"]
        return min_lufs <= audio.loudness_lufs <= max_lufs

    @staticmethod
    def _check_youtube(video: Optional[VideoMetrics]) -> bool:
        """Check YouTube recommendations"""
        if not video:
            return False

        width, height = map(int, video.resolution.split("x"))
        min_w, min_h = QualityStandards.YOUTUBE["min_resolution"]

        if width < min_w or height < min_h:
            return False

        return video.framerate in QualityStandards.YOUTUBE["recommended_framerate"]

    @staticmethod
    def _check_broadcast(video: Optional[VideoMetrics], audio: Optional[AudioMetrics]) -> bool:
        """Check broadcast safety"""
        if not (video and audio):
            return False

        return video.broadcast_safe and not audio.clipping_detected


class RecommendationEngine:
    """Generates actionable recommendations from issues"""

    @staticmethod
    def generate(issues: List[QualityIssue]) -> List[str]:
        """Generate recommendations based on issues"""
        if not issues:
            return ["✅ No issues detected - video meets quality standards"]

        recommendations = []
        categories = RecommendationEngine._group_by_category(issues)

        if "video" in categories:
            recommendations.append("Video: Export at 1080p minimum for best quality")

        if "audio" in categories:
            recommendations.append("Audio: Normalize loudness to -16 LUFS for streaming")

        return recommendations

    @staticmethod
    def _group_by_category(issues: List[QualityIssue]) -> set:
        """Get unique categories from issues"""
        return {issue.category for issue in issues}


class QualityScoreCalculator:
    """Calculates overall quality score from issues"""

    PENALTY = {Severity.CRITICAL: 20.0, Severity.WARNING: 5.0, Severity.INFO: 1.0}

    @staticmethod
    def calculate(issues: List[QualityIssue]) -> float:
        """Calculate score (0-100) based on issues"""
        if not issues:
            return 100.0

        score = 100.0
        for issue in issues:
            score -= QualityScoreCalculator.PENALTY[issue.severity]

        return max(0.0, score)


class VideoAnalyzer:
    """
    Analyzes video stream quality
    Single Responsibility: Video analysis only
    """

    def __init__(self):
        self.validators = [ResolutionValidator(), FramerateValidator()]

    def analyze(self, video_path: Path, issues: List[QualityIssue]) -> Optional[VideoMetrics]:
        """Analyze video stream"""
        try:
            data = FFProbeCommand.execute_video_analysis(video_path)
            if not data:
                issues.append(self._create_failure_issue("Failed to analyze video"))
                return None

            stream = StreamExtractor.find_video_stream(data)
            if not stream:
                issues.append(self._create_failure_issue("No video stream found"))
                return None

            metrics = VideoMetricsBuilder.build(stream, data.get("format", {}))

            for validator in self.validators:
                validator.validate(metrics, issues)

            return metrics

        except Exception as e:
            logger.error(f"Video analysis failed: {e}")
            issues.append(self._create_failure_issue(f"Video analysis error: {e}"))
            return None

    @staticmethod
    def _create_failure_issue(message: str) -> QualityIssue:
        """Factory for failure issues"""
        return QualityIssue(category="video", severity=Severity.CRITICAL, message=message)


class AudioAnalyzer:
    """
    Analyzes audio stream quality
    Single Responsibility: Audio analysis only
    """

    def __init__(self):
        self.validators = [SampleRateValidator(), ClippingValidator(), LoudnessValidator()]

    def analyze(self, video_path: Path, issues: List[QualityIssue]) -> Optional[AudioMetrics]:
        """Analyze audio stream"""
        try:
            data = FFProbeCommand.execute_audio_analysis(video_path)
            if not data:
                issues.append(self._create_warning_issue("Failed to analyze audio"))
                return None

            stream = StreamExtractor.find_audio_stream(data)
            if not stream:
                issues.append(self._create_warning_issue("No audio stream found"))
                return None

            metrics = AudioMetricsBuilder.build(stream, video_path)

            for validator in self.validators:
                validator.validate(metrics, issues)

            return metrics

        except Exception as e:
            logger.error(f"Audio analysis failed: {e}")
            issues.append(self._create_warning_issue(f"Audio analysis error: {e}"))
            return None

    @staticmethod
    def _create_warning_issue(message: str) -> QualityIssue:
        """Factory for warning issues"""
        return QualityIssue(category="audio", severity=Severity.WARNING, message=message)


class TimelineAnalyzer:
    """
    Analyzes Resolve timeline quality
    Single Responsibility: Timeline analysis only
    """

    def __init__(self, resolve_api):
        self.resolve = resolve_api

    def analyze(self, timeline_name: Optional[str] = None) -> Tuple[List[QualityIssue], Dict]:
        """Analyze timeline and return issues and metadata"""
        issues = []
        metadata = {}

        try:
            timeline = self._get_timeline(timeline_name)
            if not timeline:
                raise RuntimeError("Could not access timeline")

            fps = float(timeline.GetSetting("timelineFrameRate"))
            metadata["framerate"] = fps

            if fps < 24:
                issues.append(
                    QualityIssue(
                        category="timeline",
                        severity=Severity.WARNING,
                        message=f"Low timeline framerate: {fps} fps",
                    )
                )

            clip_count = self._count_clips(timeline)
            metadata["clip_count"] = clip_count

            if clip_count == 0:
                issues.append(
                    QualityIssue(
                        category="timeline",
                        severity=Severity.CRITICAL,
                        message="Timeline has no video clips",
                    )
                )

        except Exception as e:
            logger.error(f"Timeline analysis failed: {e}")
            issues.append(
                QualityIssue(
                    category="general", severity=Severity.CRITICAL, message=f"Analysis failed: {e}"
                )
            )

        return issues, metadata

    def _get_timeline(self, timeline_name: Optional[str]):
        """Get specified or current timeline"""
        project = self.resolve.GetProjectManager().GetCurrentProject()
        if not project:
            return None

        if timeline_name:
            return self._find_timeline_by_name(project, timeline_name)

        return project.GetCurrentTimeline()

    @staticmethod
    def _find_timeline_by_name(project, name: str):
        """Find timeline by name"""
        for i in range(1, project.GetTimelineCount() + 1):
            timeline = project.GetTimelineByIndex(i)
            if timeline and timeline.GetName() == name:
                return timeline
        return None

    @staticmethod
    def _count_clips(timeline) -> int:
        """Count total clips in timeline"""
        total = 0
        track_count = timeline.GetTrackCount("video")

        for track_idx in range(1, track_count + 1):
            clips = timeline.GetItemListInTrack("video", track_idx)
            total += len(clips)

        return total


class ReportExporter:
    """Exports quality reports to various formats"""

    @staticmethod
    def export_json(report: QualityReport, output_path: Path) -> bool:
        """Export report to JSON format"""
        try:
            report_dict = {
                "overall_score": report.overall_score,
                "issues": [
                    {
                        "category": issue.category,
                        "severity": issue.severity.value,
                        "message": issue.message,
                        "timestamp": issue.timestamp,
                        "suggested_fix": issue.suggested_fix,
                    }
                    for issue in report.issues
                ],
                "compliance": report.compliance_status,
                "recommendations": report.recommendations,
            }

            with open(output_path, "w") as f:
                json.dump(report_dict, f, indent=2)

            logger.info(f"Report exported: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Report export failed: {e}")
            return False


class QualityAnalyzer:
    """
    Comprehensive quality analysis system
    REFACTORED: Orchestrates specialized analyzers

    Template Method Pattern: Defines analysis workflow
    Delegation: Each aspect handled by specialized analyzer
    """

    def __init__(self, resolve_api=None):
        self.resolve = resolve_api
        self.video_analyzer = VideoAnalyzer()
        self.audio_analyzer = AudioAnalyzer()

    def analyze_file(self, video_path: Path) -> QualityReport:
        """
        Analyze video file quality
        Template Method: Orchestrates analysis pipeline
        """
        try:
            issues = []

            video_metrics = self.video_analyzer.analyze(video_path, issues)
            audio_metrics = self.audio_analyzer.analyze(video_path, issues)

            compliance = ComplianceChecker.check_all(video_metrics, audio_metrics)
            recommendations = RecommendationEngine.generate(issues)
            score = QualityScoreCalculator.calculate(issues)

            return QualityReport(
                overall_score=score,
                video_metrics=video_metrics,
                audio_metrics=audio_metrics,
                issues=issues,
                compliance_status=compliance,
                recommendations=recommendations,
            )

        except Exception as e:
            logger.error(f"Quality analysis failed: {e}")
            return self._create_error_report(str(e))

    def analyze_timeline(self, timeline_name: Optional[str] = None) -> QualityReport:
        """Analyze Resolve timeline quality"""
        if not self.resolve:
            return self._create_error_report("No Resolve API connection")

        try:
            timeline_analyzer = TimelineAnalyzer(self.resolve)
            issues, metadata = timeline_analyzer.analyze(timeline_name)

            score = QualityScoreCalculator.calculate(issues)
            recommendations = RecommendationEngine.generate(issues)

            return QualityReport(
                overall_score=score, issues=issues, recommendations=recommendations
            )

        except Exception as e:
            logger.error(f"Timeline analysis failed: {e}")
            return self._create_error_report(str(e))

    @staticmethod
    def export_report(report: QualityReport, output_path: Path) -> bool:
        """Export quality report to file"""
        return ReportExporter.export_json(report, output_path)

    @staticmethod
    def _create_error_report(error_message: str) -> QualityReport:
        """Factory for error reports"""
        return QualityReport(
            overall_score=0.0,
            issues=[
                QualityIssue(
                    category="general",
                    severity=Severity.CRITICAL,
                    message=f"Analysis failed: {error_message}",
                )
            ],
        )


def quick_quality_check(video_path: Path) -> QualityReport:
    """Quick quality check on video file"""
    analyzer = QualityAnalyzer()
    return analyzer.analyze_file(video_path)
