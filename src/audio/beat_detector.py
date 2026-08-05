"""
Music Beat Detection and Synchronization
Professional beat detection using librosa for rhythm-aware editing

Analyzes audio to:
- Detect musical beats and tempo
- Snap edit points to rhythm
- Create beat markers in timeline
- Suggest cut points aligned with music
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class Beat:
    """Represents a detected beat in audio"""

    time: float  # Time in seconds
    strength: float  # Beat strength (0.0 to 1.0)
    tempo: Optional[float] = None  # BPM if available
    bar_position: Optional[int] = None  # Position in bar (1, 2, 3, 4)


@dataclass
class BeatAnalysis:
    """Complete beat analysis results"""

    beats: List[Beat]
    tempo: float  # Average BPM
    tempo_confidence: float  # 0.0 to 1.0
    total_beats: int
    duration: float  # Audio duration in seconds


class BeatDetectionError(Exception):
    """Raised when beat detection fails"""

    pass


class BeatDetector:
    """
    Professional beat detection for rhythm-aware editing.

    Uses librosa's advanced beat tracking algorithms to detect
    musical beats and provide cut points aligned with rhythm.

    Example:
        >>> detector = BeatDetector()
        >>> analysis = detector.detect_beats("music.mp3")
        >>> cut_points = detector.snap_cuts_to_beats([10.5, 25.3], analysis)
    """

    def __init__(self, config=None):
        """
        Initialize beat detector.

        Args:
            config: Optional BeatSyncConfig instance
        """
        self.config = config or get_config().beat_sync

        # Validate librosa availability
        try:
            import librosa

            self.librosa = librosa
            self._available = True
        except ImportError:
            logger.warning("librosa not available. Install with: pip install librosa")
            self._available = False
            self.librosa = None

    def is_available(self) -> bool:
        """
        Check if beat detection is available.

        Returns:
            True if librosa is installed and ready
        """
        return self._available

    def detect_beats(
        self, audio_path: str, start_time: float = 0.0, duration: Optional[float] = None
    ) -> BeatAnalysis:
        """
        Detect beats in audio file.

        Args:
            audio_path: Path to audio file
            start_time: Start time in seconds (default: 0.0)
            duration: Duration to analyze in seconds (None = full file)

        Returns:
            BeatAnalysis with detected beats and tempo

        Raises:
            BeatDetectionError: If detection fails
        """
        if not self.is_available():
            raise BeatDetectionError(
                "Beat detection not available. Install librosa: pip install librosa"
            )

        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise BeatDetectionError(f"Audio file not found: {audio_path}")

        try:
            logger.info(f"Analyzing beats in {audio_file.name}...")

            # Load audio
            y, sr = self.librosa.load(
                str(audio_file),
                offset=start_time,
                duration=duration,
                sr=None,  # Use native sample rate
            )

            audio_duration = len(y) / sr
            logger.debug(f"Loaded {audio_duration:.2f}s of audio at {sr}Hz sample rate")

            # Detect tempo and beats
            tempo, beat_frames = self.librosa.beat.beat_track(
                y=y,
                sr=sr,
                hop_length=self.config.hop_length,
                start_bpm=120.0,  # Initial guess
                tightness=100,  # How closely to follow tempo changes
            )

            # Convert frames to time
            beat_times = self.librosa.frames_to_time(
                beat_frames, sr=sr, hop_length=self.config.hop_length
            )

            # Get onset envelope for beat strength
            onset_env = self.librosa.onset.onset_strength(
                y=y, sr=sr, hop_length=self.config.hop_length
            )

            # Calculate beat strengths
            beat_strengths = []
            for frame in beat_frames:
                if frame < len(onset_env):
                    strength = onset_env[frame]
                    # Normalize to 0-1 range
                    normalized_strength = min(strength / np.max(onset_env), 1.0)
                    beat_strengths.append(normalized_strength)
                else:
                    beat_strengths.append(0.5)  # Default strength

            # Validate tempo range
            tempo_confidence = 1.0
            if not self.config.min_tempo <= tempo <= self.config.max_tempo:
                logger.warning(
                    f"Detected tempo {tempo:.1f} BPM outside configured range "
                    f"({self.config.min_tempo}-{self.config.max_tempo})"
                )
                tempo_confidence = 0.5
                # Clamp to range
                tempo = max(self.config.min_tempo, min(tempo, self.config.max_tempo))

            # Create Beat objects
            beats = []
            for i, (time, strength) in enumerate(zip(beat_times, beat_strengths)):
                # Adjust time for start offset
                absolute_time = start_time + time

                # Calculate bar position (assuming 4/4 time)
                bar_position = (i % 4) + 1

                beats.append(
                    Beat(
                        time=absolute_time,
                        strength=float(strength),
                        tempo=float(tempo),
                        bar_position=bar_position,
                    )
                )

            analysis = BeatAnalysis(
                beats=beats,
                tempo=float(tempo),
                tempo_confidence=tempo_confidence,
                total_beats=len(beats),
                duration=audio_duration,
            )

            logger.info(
                f"Detected {len(beats)} beats at {tempo:.1f} BPM "
                f"(confidence: {tempo_confidence:.2f})"
            )

            return analysis

        except Exception as e:
            logger.error(f"Beat detection failed: {e}")
            raise BeatDetectionError(f"Failed to detect beats: {e}") from e

    def snap_cuts_to_beats(
        self, cut_times: List[float], analysis: BeatAnalysis
    ) -> List[Tuple[float, float]]:
        """
        Snap cut points to nearest beats.

        Args:
            cut_times: List of desired cut times in seconds
            analysis: BeatAnalysis from detect_beats()

        Returns:
            List of (original_time, snapped_time) tuples
        """
        if not analysis.beats:
            logger.warning("No beats available for snapping")
            return [(t, t) for t in cut_times]

        snapped_cuts = []

        for cut_time in cut_times:
            # Find nearest beat
            nearest_beat = min(analysis.beats, key=lambda b: abs(b.time - cut_time))

            # Check if within snap tolerance
            distance = abs(nearest_beat.time - cut_time)
            if distance <= self.config.snap_tolerance:
                snapped_time = nearest_beat.time
                logger.debug(
                    f"Snapped cut at {cut_time:.2f}s to beat at "
                    f"{snapped_time:.2f}s (offset: {distance:.3f}s)"
                )
            else:
                # Too far from any beat, keep original
                snapped_time = cut_time
                logger.debug(
                    f"Cut at {cut_time:.2f}s too far from nearest beat "
                    f"({distance:.3f}s > {self.config.snap_tolerance:.3f}s)"
                )

            snapped_cuts.append((cut_time, snapped_time))

        return snapped_cuts

    def get_beat_markers(
        self, analysis: BeatAnalysis, every_n_beats: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Generate timeline markers for beats.

        Args:
            analysis: BeatAnalysis from detect_beats()
            every_n_beats: Create marker every N beats (default: 4 = every bar)

        Returns:
            List of marker dictionaries for Resolve
        """
        markers = []

        for i, beat in enumerate(analysis.beats):
            # Only create markers at specified intervals
            if i % every_n_beats == 0:
                bar_number = (i // every_n_beats) + 1

                # Strong beats (downbeats) get different color
                color = "Purple" if beat.bar_position == 1 else "Pink"

                markers.append(
                    {
                        "time": beat.time,
                        "name": f"Bar {bar_number}",
                        "color": color,
                        "note": f"Beat {i+1} | {analysis.tempo:.1f} BPM",
                    }
                )

        logger.info(f"Generated {len(markers)} beat markers " f"(every {every_n_beats} beats)")

        return markers

    def suggest_cut_points(
        self,
        analysis: BeatAnalysis,
        segment_length: float = 4.0,
        prefer_downbeats: bool = True,
    ) -> List[float]:
        """
        Suggest optimal cut points based on beat analysis.

        Args:
            analysis: BeatAnalysis from detect_beats()
            segment_length: Target segment length in seconds
            prefer_downbeats: Prefer cuts on downbeats (bar_position == 1)

        Returns:
            List of suggested cut times in seconds
        """
        if not analysis.beats:
            return []

        # Calculate beats per segment
        beats_per_second = analysis.tempo / 60.0
        _ = segment_length * beats_per_second

        cut_points = []
        current_time = 0.0

        while current_time < analysis.duration:
            # Find beats near target cut point
            target_time = current_time + segment_length
            nearby_beats = [
                b for b in analysis.beats if abs(b.time - target_time) <= segment_length * 0.5
            ]

            if not nearby_beats:
                # No beats nearby, use target time
                cut_points.append(target_time)
                current_time = target_time
                continue

            # Select best beat
            if prefer_downbeats:
                # Try to find a downbeat
                downbeats = [b for b in nearby_beats if b.bar_position == 1]
                if downbeats:
                    # Choose downbeat closest to target
                    best_beat = min(downbeats, key=lambda b: abs(b.time - target_time))
                else:
                    # No downbeat available, use strongest beat
                    best_beat = max(nearby_beats, key=lambda b: b.strength)
            else:
                # Use strongest beat
                best_beat = max(nearby_beats, key=lambda b: b.strength)

            cut_points.append(best_beat.time)
            current_time = best_beat.time


        cut_points = [c for c in cut_points if c <= analysis.duration]
        logger.info(f"Suggested {len(cut_points)} cut points " f"(~{segment_length:.1f}s segments)")

        return cut_points



    def analyze_tempo_changes(
        self, audio_path: str, window_size: float = 10.0
    ) -> List[Dict[str, Any]]:
        """
        Analyze tempo changes throughout audio.

        Args:
            audio_path: Path to audio file
            window_size: Analysis window size in seconds

        Returns:
            List of tempo change points with timestamps
        """
        if not self.is_available():
            raise BeatDetectionError("Beat detection not available")

        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise BeatDetectionError(f"Audio file not found: {audio_path}")

        try:
            # Load full audio
            y, sr = self.librosa.load(str(audio_file), sr=None)
            duration = len(y) / sr

            tempo_changes = []
            current_time = 0.0

            while current_time < duration:
                # Analyze window
                analysis = self.detect_beats(
                    audio_path, start_time=current_time, duration=window_size
                )

                tempo_changes.append(
                    {
                        "time": current_time,
                        "tempo": analysis.tempo,
                        "confidence": analysis.tempo_confidence,
                        "beats": analysis.total_beats,
                    }
                )

                current_time += window_size

            # Detect significant tempo changes
            significant_changes = []
            for i in range(1, len(tempo_changes)):
                prev = tempo_changes[i - 1]
                curr = tempo_changes[i]

                tempo_diff = abs(curr["tempo"] - prev["tempo"])
                if tempo_diff > 10.0:  # 10 BPM threshold
                    significant_changes.append(
                        {
                            "time": curr["time"],
                            "old_tempo": prev["tempo"],
                            "new_tempo": curr["tempo"],
                            "change": tempo_diff,
                        }
                    )

            if significant_changes:
                logger.info(f"Detected {len(significant_changes)} significant tempo changes")
            else:
                logger.info("No significant tempo changes detected")

            return significant_changes

        except Exception as e:
            logger.error(f"Tempo analysis failed: {e}")
            raise BeatDetectionError(f"Failed to analyze tempo: {e}") from e

    def __repr__(self) -> str:
        status = "available" if self.is_available() else "unavailable"
        return f"<BeatDetector {status}>"
