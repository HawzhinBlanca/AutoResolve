"""
Video Intelligence Report — Structured Output from Gemini Analysis

Provides Pydantic models for the full Gemini video analysis output,
plus a high-level orchestrator that runs the complete pipeline.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    """Single transcript segment with timing and speaker."""
    t0: float
    t1: float
    text: str
    speaker: Optional[str] = None
    confidence: float = 0.9


@dataclass
class SceneDescription:
    """Visual description of a single scene."""
    start: float
    end: float
    description: str
    location: str = ""
    time_of_day: str = ""
    shot_type: str = ""
    dominant_colors: List[str] = field(default_factory=list)
    mood: str = ""


@dataclass
class KeyMoment:
    """An emotionally or editorially significant moment."""
    time: float
    type: str  # emotional_peak, laugh, dramatic_pause, reaction, key_point, surprise
    description: str
    importance: float = 0.5


@dataclass
class Chapter:
    """YouTube-style chapter with title and summary."""
    start: float
    end: float
    title: str
    summary: str = ""


@dataclass
class CutSuggestion:
    """AI-suggested trim point."""
    start: float
    end: float
    reason: str  # dead_air, repetition, tangent, filler, mistake
    description: str
    confidence: float = 0.5


@dataclass
class BrollSuggestion:
    """B-roll insertion recommendation."""
    insert_at: float
    duration: float
    search_query: str
    reason: str


@dataclass
class AudioQualityReport:
    """Audio quality assessment."""
    overall_rating: str = "unknown"  # good, fair, poor
    background_noise: str = "unknown"  # low, medium, high
    echo: bool = False
    wind: bool = False
    mic_proximity: str = "unknown"  # close, medium, far
    recommendations: List[str] = field(default_factory=list)


@dataclass
class SpeakerInfo:
    """Speaker diarization data."""
    id: str
    speaking_time_pct: float = 0.0
    description: str = ""


@dataclass
class ColorMoodAnalysis:
    """Color and mood analysis."""
    overall_palette: List[str] = field(default_factory=list)
    overall_mood: str = ""
    lut_recommendation: str = ""
    per_scene_notes: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class TechnicalQCReport:
    """Technical quality control."""
    resolution_adequate: bool = True
    needs_stabilization: bool = False
    has_interlacing: bool = False
    framerate_notes: str = ""
    codec_notes: str = ""


@dataclass
class VideoIntelligenceReport:
    """
    Complete structured output from Gemini video analysis.

    This is the single comprehensive report that all downstream modules
    (creative director, transcript director, B-roll selector, etc.) consume.
    """
    # Source metadata
    video_path: str = ""
    provider: str = ""
    model: str = ""
    analyzed_at: str = ""

    # Core analysis
    transcript_language: str = ""
    transcript_segments: List[TranscriptSegment] = field(default_factory=list)
    scenes: List[SceneDescription] = field(default_factory=list)
    key_moments: List[KeyMoment] = field(default_factory=list)
    chapters: List[Chapter] = field(default_factory=list)
    cut_suggestions: List[CutSuggestion] = field(default_factory=list)
    broll_suggestions: List[BrollSuggestion] = field(default_factory=list)

    # Quality analysis
    color_mood: Optional[ColorMoodAnalysis] = None
    audio_quality: Optional[AudioQualityReport] = None
    technical_qc: Optional[TechnicalQCReport] = None

    # People
    speakers: List[SpeakerInfo] = field(default_factory=list)

    # Free-form
    editorial_notes: str = ""

    @classmethod
    def from_gemini_response(cls, raw: Dict[str, Any], video_path: str = "") -> "VideoIntelligenceReport":
        """Parse raw Gemini JSON response into a structured report."""
        report = cls(
            video_path=video_path,
            provider=raw.get("_provider", "unknown"),
            model=raw.get("_model", "unknown"),
            analyzed_at=raw.get("_analyzed_at", ""),
            editorial_notes=raw.get("editorial_notes", ""),
        )

        # Transcript
        tx = raw.get("transcript", {})
        if isinstance(tx, dict):
            report.transcript_language = tx.get("language", "")
            for seg in tx.get("segments", []):
                report.transcript_segments.append(TranscriptSegment(
                    t0=float(seg.get("t0", seg.get("start", 0))),
                    t1=float(seg.get("t1", seg.get("end", 0))),
                    text=seg.get("text", ""),
                    speaker=seg.get("speaker"),
                    confidence=float(seg.get("confidence", 0.9)),
                ))

        # Scenes
        for s in raw.get("scenes", []):
            report.scenes.append(SceneDescription(
                start=float(s.get("start", 0)),
                end=float(s.get("end", 0)),
                description=s.get("description", ""),
                location=s.get("location", ""),
                time_of_day=s.get("time_of_day", ""),
                shot_type=s.get("shot_type", ""),
                dominant_colors=s.get("dominant_colors", []),
                mood=s.get("mood", ""),
            ))

        # Key moments
        for km in raw.get("key_moments", []):
            report.key_moments.append(KeyMoment(
                time=float(km.get("time", 0)),
                type=km.get("type", ""),
                description=km.get("description", ""),
                importance=float(km.get("importance", 0.5)),
            ))

        # Chapters
        for ch in raw.get("chapters", []):
            report.chapters.append(Chapter(
                start=float(ch.get("start", 0)),
                end=float(ch.get("end", 0)),
                title=ch.get("title", ""),
                summary=ch.get("summary", ""),
            ))

        # Cut suggestions
        for cs in raw.get("cut_suggestions", []):
            report.cut_suggestions.append(CutSuggestion(
                start=float(cs.get("start", 0)),
                end=float(cs.get("end", 0)),
                reason=cs.get("reason", ""),
                description=cs.get("description", ""),
                confidence=float(cs.get("confidence", 0.5)),
            ))

        # B-roll suggestions
        for br in raw.get("broll_suggestions", []):
            report.broll_suggestions.append(BrollSuggestion(
                insert_at=float(br.get("insert_at", 0)),
                duration=float(br.get("duration", 5)),
                search_query=br.get("search_query", ""),
                reason=br.get("reason", ""),
            ))

        # Color/mood
        cm = raw.get("color_mood", {})
        if cm:
            report.color_mood = ColorMoodAnalysis(
                overall_palette=cm.get("overall_palette", []),
                overall_mood=cm.get("overall_mood", ""),
                lut_recommendation=cm.get("lut_recommendation", ""),
                per_scene_notes=cm.get("per_scene_notes", []),
            )

        # Audio quality
        aq = raw.get("audio_quality", {})
        if aq:
            report.audio_quality = AudioQualityReport(
                overall_rating=aq.get("overall_rating", "unknown"),
                background_noise=aq.get("background_noise", "unknown"),
                echo=bool(aq.get("echo", False)),
                wind=bool(aq.get("wind", False)),
                mic_proximity=aq.get("mic_proximity", "unknown"),
                recommendations=aq.get("recommendations", []),
            )

        # Technical QC
        tqc = raw.get("technical_qc", {})
        if tqc:
            report.technical_qc = TechnicalQCReport(
                resolution_adequate=bool(tqc.get("resolution_adequate", True)),
                needs_stabilization=bool(tqc.get("needs_stabilization", False)),
                has_interlacing=bool(tqc.get("has_interlacing", False)),
                framerate_notes=tqc.get("framerate_notes", ""),
                codec_notes=tqc.get("codec_notes", ""),
            )

        # Speakers
        for sp in raw.get("speakers", []):
            report.speakers.append(SpeakerInfo(
                id=sp.get("id", "Unknown"),
                speaking_time_pct=float(sp.get("speaking_time_pct", 0)),
                description=sp.get("description", ""),
            ))

        return report

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for API response / JSON storage."""
        import dataclasses
        return dataclasses.asdict(self)


def run_video_intelligence(video_path: str) -> VideoIntelligenceReport:
    """
    High-level orchestrator: run full Gemini analysis and return structured report.

    Usage:
        report = run_video_intelligence("/path/to/video.mp4")
        print(report.chapters)
        print(report.cut_suggestions)
        print(report.editorial_notes)
    """
    from src.ops.gemini_client import get_gemini_client

    client = get_gemini_client()
    logger.info("Running full video intelligence analysis on: %s", video_path)
    start = time.time()

    raw = client.analyze_video(video_path)

    if raw.get("_skipped"):
        logger.warning("Video intelligence skipped: %s", raw.get("_error", "unknown"))
        return VideoIntelligenceReport(video_path=video_path)

    report = VideoIntelligenceReport.from_gemini_response(raw, video_path=video_path)

    elapsed = time.time() - start
    logger.info(
        "Video intelligence complete: %d scenes, %d segments, %d chapters, %d cuts — %.1fs",
        len(report.scenes),
        len(report.transcript_segments),
        len(report.chapters),
        len(report.cut_suggestions),
        elapsed,
    )

    return report
