"""
Video Intelligence Schemas & Report — Pydantic Models

These serve double duty:
1. As `response_schema` for Gemini SDK structured output enforcement
2. As the internal typed report format consumed by all downstream modules

Architecture: One schema per analysis pass, assembled into VideoIntelligenceReport.
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ─── Pass 1: Transcription ──────────────────────────────────────────────


class TranscriptSegment(BaseModel):
    """Single transcript segment with timing and speaker."""

    t0: float = Field(description="Start time in seconds")
    t1: float = Field(description="End time in seconds")
    text: str = Field(description="Transcribed text in original language")
    speaker: Optional[str] = Field(None, description="Speaker label (e.g., 'Speaker 1')")
    confidence: float = Field(0.9, ge=0.0, le=1.0, description="Transcription confidence 0-1")


class TranscriptSchema(BaseModel):
    """Pass 1 response schema — transcription with speaker diarization."""

    language: str = Field(description="ISO 639-1 language code (e.g., 'ku', 'ar', 'en')")
    language_name: str = Field("", description="Human-readable language name")
    segments: List[TranscriptSegment] = Field(default_factory=list)


# ─── Pass 2: Visual Scene Analysis ──────────────────────────────────────


class SceneDescription(BaseModel):
    """Visual description of a single scene/shot."""

    start: float = Field(description="Scene start time in seconds")
    end: float = Field(description="Scene end time in seconds")
    description: str = Field(description="Natural language description of the scene")
    location: str = Field("", description="Location type (indoor, outdoor, studio, etc.)")
    time_of_day: str = Field("", description="Time of day if visible (morning, afternoon, night)")
    shot_type: str = Field(
        "",
        description="Camera shot type: wide, medium, close-up, extreme close-up, aerial, POV",
    )
    dominant_colors: List[str] = Field(default_factory=list, description="Dominant color descriptions")
    mood: str = Field("", description="Emotional mood of the scene")


class KeyMoment(BaseModel):
    """An emotionally or editorially significant moment."""

    time: float = Field(description="Timestamp in seconds")
    type: str = Field(
        description="Moment type: emotional_peak, laugh, dramatic_pause, reaction, key_point, surprise",
    )
    description: str = Field(description="What makes this moment significant")
    importance: float = Field(0.5, ge=0.0, le=1.0, description="Importance score 0-1")


class BrollSuggestion(BaseModel):
    """B-roll insertion recommendation with search query."""

    insert_at: float = Field(description="Timestamp to insert B-roll (seconds)")
    duration: float = Field(5.0, description="Suggested B-roll duration (seconds)")
    search_query: str = Field(description="Stock footage search query (e.g., 'city skyline timelapse')")
    reason: str = Field(description="Why B-roll is needed at this point")


class ColorMoodAnalysis(BaseModel):
    """Color palette and mood analysis."""

    overall_palette: List[str] = Field(default_factory=list, description="Overall color palette")
    overall_mood: str = Field("", description="Overall visual mood")
    lut_recommendation: str = Field("", description="Recommended LUT or color grade style")


class ScenesSchema(BaseModel):
    """Pass 2 response schema — visual scene analysis, key moments, color, B-roll."""

    scenes: List[SceneDescription] = Field(default_factory=list)
    key_moments: List[KeyMoment] = Field(default_factory=list)
    broll_suggestions: List[BrollSuggestion] = Field(default_factory=list)
    color_mood: Optional[ColorMoodAnalysis] = None


# ─── Pass 3: Editorial Intelligence ─────────────────────────────────────


class Chapter(BaseModel):
    """YouTube-style chapter with title and summary."""

    start: float = Field(description="Chapter start time in seconds")
    end: float = Field(description="Chapter end time in seconds")
    title: str = Field(description="Short, descriptive chapter title")
    summary: str = Field("", description="One-sentence chapter summary")


class CutSuggestion(BaseModel):
    """AI-suggested trim point."""

    start: float = Field(description="Cut region start (seconds)")
    end: float = Field(description="Cut region end (seconds)")
    reason: str = Field(description="Reason: dead_air, repetition, tangent, filler, mistake")
    description: str = Field(description="What should be cut and why")
    confidence: float = Field(0.5, ge=0.0, le=1.0)


class SpeakerInfo(BaseModel):
    """Speaker diarization summary."""

    id: str = Field(description="Speaker label")
    speaking_time_pct: float = Field(0.0, description="Percentage of total speaking time")
    description: str = Field("", description="Brief speaker description")


class AudioQualityReport(BaseModel):
    """Audio quality assessment."""

    overall_rating: str = Field("unknown", description="good, fair, or poor")
    background_noise: str = Field("unknown", description="low, medium, or high")
    echo: bool = Field(False)
    wind: bool = Field(False)
    mic_proximity: str = Field("unknown", description="close, medium, or far")
    recommendations: List[str] = Field(default_factory=list)


class EditorialSchema(BaseModel):
    """Pass 3 response schema — editorial intelligence (needs transcript context)."""

    chapters: List[Chapter] = Field(default_factory=list)
    cut_suggestions: List[CutSuggestion] = Field(default_factory=list)
    speakers: List[SpeakerInfo] = Field(default_factory=list)
    audio_quality: Optional[AudioQualityReport] = None
    editorial_notes: str = Field(
        "", description="Free-form editorial advice for the video editor"
    )


# ─── Pass 4: Technical QC ───────────────────────────────────────────────


class TechnicalQCSchema(BaseModel):
    """Pass 4 response schema — technical quality control."""

    resolution_adequate: bool = Field(True, description="Is the resolution sufficient for delivery?")
    needs_stabilization: bool = Field(False, description="Does the footage need stabilization?")
    has_interlacing: bool = Field(False, description="Are there interlacing artifacts?")
    framerate_notes: str = Field("", description="Framerate observations")
    codec_notes: str = Field("", description="Codec and compression quality notes")
    exposure_notes: str = Field("", description="Exposure and dynamic range observations")
    focus_notes: str = Field("", description="Focus and sharpness observations")


# ─── Assembled Report ───────────────────────────────────────────────────


class PassResult(BaseModel):
    """Result of a single analysis pass — tracks success/failure independently."""

    pass_name: str
    status: str = "pending"  # pending, running, completed, failed
    duration_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: Optional[str] = None


class VideoIntelligenceReport(BaseModel):
    """
    Complete structured output from Gemini video analysis.

    Assembled from 4 independent analysis passes. Each pass can succeed or
    fail independently — a failed scene pass doesn't prevent transcript delivery.
    """

    # Source metadata
    video_path: str = ""
    provider: str = ""
    model: str = ""
    analyzed_at: str = ""
    file_session_name: str = ""

    # Pass 1: Transcription
    transcript_language: str = ""
    transcript_language_name: str = ""
    transcript_segments: List[TranscriptSegment] = Field(default_factory=list)

    # Pass 2: Visual Scenes
    scenes: List[SceneDescription] = Field(default_factory=list)
    key_moments: List[KeyMoment] = Field(default_factory=list)
    broll_suggestions: List[BrollSuggestion] = Field(default_factory=list)
    color_mood: Optional[ColorMoodAnalysis] = None

    # Pass 3: Editorial
    chapters: List[Chapter] = Field(default_factory=list)
    cut_suggestions: List[CutSuggestion] = Field(default_factory=list)
    speakers: List[SpeakerInfo] = Field(default_factory=list)
    audio_quality: Optional[AudioQualityReport] = None
    editorial_notes: str = ""

    # Pass 4: Technical QC
    technical_qc: Optional[TechnicalQCSchema] = None

    # Pass tracking
    passes: List[PassResult] = Field(default_factory=list)

    def merge_transcript(self, schema: TranscriptSchema) -> None:
        """Merge Pass 1 results into report."""
        self.transcript_language = schema.language
        self.transcript_language_name = schema.language_name
        self.transcript_segments = schema.segments

    def merge_scenes(self, schema: ScenesSchema) -> None:
        """Merge Pass 2 results into report."""
        self.scenes = schema.scenes
        self.key_moments = schema.key_moments
        self.broll_suggestions = schema.broll_suggestions
        self.color_mood = schema.color_mood

    def merge_editorial(self, schema: EditorialSchema) -> None:
        """Merge Pass 3 results into report."""
        self.chapters = schema.chapters
        self.cut_suggestions = schema.cut_suggestions
        self.speakers = schema.speakers
        self.audio_quality = schema.audio_quality
        self.editorial_notes = schema.editorial_notes

    def merge_technical_qc(self, schema: TechnicalQCSchema) -> None:
        """Merge Pass 4 results into report."""
        self.technical_qc = schema

    @property
    def total_cost_usd(self) -> float:
        return sum(p.cost_usd for p in self.passes)

    @property
    def total_tokens(self) -> int:
        return sum(p.input_tokens + p.output_tokens for p in self.passes)

    @property
    def all_passes_completed(self) -> bool:
        return all(p.status == "completed" for p in self.passes)

    @property
    def successful_passes(self) -> List[str]:
        return [p.pass_name for p in self.passes if p.status == "completed"]

    @property
    def failed_passes(self) -> List[str]:
        return [p.pass_name for p in self.passes if p.status == "failed"]

    def to_transcript_dict(self) -> Dict[str, Any]:
        """Convert to legacy AutoResolve transcript format for backward compat."""
        return {
            "language": self.transcript_language,
            "segments": [
                {
                    "t0": seg.t0,
                    "t1": seg.t1,
                    "text": seg.text,
                    "confidence": seg.confidence,
                    "speaker": seg.speaker,
                }
                for seg in self.transcript_segments
            ],
            "meta": {
                "provider": self.provider,
                "model": self.model,
            },
        }
