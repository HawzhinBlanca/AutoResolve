"""
Planning Service - Refactored from 180-line plan() function
Follows SRP, with each component doing ONE thing
"""

import asyncio
import json
import logging
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.backend.errors import AutoResolveException, ErrorCategory

# EXPORT_DIR removed - using default path construction instead

logger = logging.getLogger(__name__)


class WeightsManager:
    """Manages planner weights with weekly rollover and clamping"""

    DEFAULT_WEIGHTS = [0.25, 0.2, 0.2, 0.2, 0.15]
    CLAMP_TOLERANCE = 0.1  # ±10% of default

    def __init__(self, export_dir: Optional[Path] = None):
        self.export_dir = export_dir or self._get_default_export_dir()
        self.weights_file = self.export_dir / "planner_weights.json"

    def _get_default_export_dir(self) -> Path:
        """Get default export directory"""
        base_dir = Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()
        return Path(os.getenv("EXPORT_DIR", str(base_dir / "exports")))

    def load_weights(self) -> List[float]:
        """Load weights from disk or return defaults"""
        try:
            if self.weights_file.exists():
                with open(self.weights_file, "r") as file:
                    data = json.load(file)
                    weights = data.get("weights")
                    if isinstance(weights, list) and len(weights) == 5:
                        return [float(w) for w in weights]
        except Exception as e:
            logger.warning(f"Failed to load weights: {e}")

        return list(self.DEFAULT_WEIGHTS)

    def save_weights(self, weights: List[float]) -> List[float]:
        """
        Save weights with weekly rollover and clamping.

        Returns:
            Clamped weights that were saved
        """
        clamped_weights = self._clamp_weights(weights)
        current_week = self._get_iso_week()

        try:
            self.export_dir.mkdir(parents=True, exist_ok=True)

            # Handle weekly rollover
            if self.weights_file.exists():
                with open(self.weights_file, "r") as file:
                    data = json.load(file)
                    previous_week = data.get("week", current_week)

                    if previous_week != current_week:
                        # New week: carry forward clamped previous weights
                        previous_weights = data.get("weights", self.DEFAULT_WEIGHTS)
                        clamped_weights = self._clamp_weights(previous_weights)
                        logger.info(f"New ISO week detected, rolling over weights: {current_week}")

            # Save to disk
            output_data = {"weights": clamped_weights, "week": current_week}
            with open(self.weights_file, "w") as file:
                json.dump(output_data, file, indent=2)

            logger.info(f"Saved planner weights: {clamped_weights}")

        except Exception as e:
            logger.error(f"Failed to save weights: {e}")

        return clamped_weights

    def _clamp_weights(self, weights: List[float]) -> List[float]:
        """Clamp each weight to ±10% of default"""
        clamped = []
        for index, weight in enumerate(weights):
            base_weight = self.DEFAULT_WEIGHTS[index] if index < len(self.DEFAULT_WEIGHTS) else 0.2
            lower_bound = base_weight * (1 - self.CLAMP_TOLERANCE)
            upper_bound = base_weight * (1 + self.CLAMP_TOLERANCE)
            clamped.append(max(lower_bound, min(upper_bound, float(weight))))

        return clamped

    def _get_iso_week(self, date: Optional[datetime] = None) -> str:
        """Get ISO year-week string (e.g., '2025-W44')"""
        target_date = date or datetime.utcnow()
        iso_year, iso_week, _ = target_date.isocalendar()
        return f"{iso_year}-W{iso_week:02d}"


class FeedbackRepository:
    """Repository for user feedback metrics"""

    def __init__(self, export_dir: Optional[Path] = None):
        self.export_dir = export_dir or self._get_default_export_dir()
        self.feedback_file = self.export_dir / "feedback.json"

    def _get_default_export_dir(self) -> Path:
        """Get default export directory"""
        base_dir = Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()
        return Path(os.getenv("EXPORT_DIR", str(base_dir / "exports")))

    def get_revert_rate(self) -> float:
        """
        Calculate revert rate from feedback data.

        Returns:
            Revert rate (0.0 to 1.0) over last 4 weeks
        """
        try:
            if not self.feedback_file.exists():
                return 0.0

            with open(self.feedback_file, "r") as file:
                feedback = json.load(file)

            total_edits = float(max(0, int(feedback.get("total_edits", 0))))
            reverted_edits = float(max(0, int(feedback.get("reverted_edits", 0))))

            if total_edits > 0:
                revert_rate = reverted_edits / total_edits
                return max(0.0, min(1.0, revert_rate))

        except Exception as e:
            logger.warning(f"Failed to load feedback: {e}")

        return 0.0


class VideoFeatureExtractor:
    """Extracts features from video analysis results"""

    def extract_silence_features(
        self, keep_windows: List[Dict], video_duration: float
    ) -> Dict[str, float]:
        """Extract silence-related features"""
        keep_duration = sum(
            max(0.0, float(window.get("end", 0.0)) - float(window.get("start", 0.0)))
            for window in keep_windows
        )

        silence_fraction = 1.0 - (keep_duration / video_duration) if video_duration > 0 else 0.0

        return {
            "silence_fraction": max(0.0, min(1.0, silence_fraction)),
            "keep_duration": keep_duration,
        }

    def extract_scene_features(self, scenes: List[Any], video_duration: float) -> Dict[str, float]:
        """Extract scene-related features"""
        cut_times = self._extract_cut_times(scenes)
        cut_density = len(cut_times) / max(1.0, video_duration)
        avg_shot_length = (video_duration / max(1, len(cut_times))) if cut_times else video_duration

        return {
            "cut_density": float(cut_density),
            "avg_shot_length": float(avg_shot_length),
            "cut_times": cut_times,
        }

    def _extract_cut_times(self, scenes: List[Any]) -> List[float]:
        """Extract and deduplicate cut times from scenes"""
        cut_times = []

        for scene in scenes:
            if isinstance(scene, dict) and "start" in scene:
                try:
                    cut_times.append(float(scene.get("start", 0.0)))
                except (ValueError, TypeError):
                    pass
            elif isinstance(scene, (int, float)):
                cut_times.append(float(scene))

        # Deduplicate and sort
        return sorted({max(0.0, time) for time in cut_times})

    def extract_asr_confidence(self, transcription_result: Dict) -> float:
        """Extract average ASR confidence from transcription"""
        confidences = []

        for segment in transcription_result.get("segments", []):
            if "confidence" in segment:
                confidences.append(float(segment["confidence"]))
            elif "avg_logprob" in segment:
                # Convert log probability to confidence (0-1)
                log_prob = float(segment["avg_logprob"])
                confidence = 1.0 / (1.0 + math.exp(-log_prob * 2.0))
                confidences.append(confidence)

        if confidences:
            return float(sum(confidences) / len(confidences))

        return 0.0


class EditPlanGenerator:
    """Generates edit plans from extracted features"""

    def generate_plan(
        self,
        keep_windows: List[Dict],
        cut_times: List[float],
    ) -> List[Dict[str, Any]]:
        """
        Generate edit plan from analysis results.

        Args:
            keep_windows: Silence-removed keep windows
            cut_times: Scene cut times

        Returns:
            List of edit actions
        """
        edits = []

        # Add keep actions from silence removal
        for window in keep_windows:
            start_time = float(window.get("start", 0.0))
            end_time = float(window.get("end", start_time))
            if end_time > start_time:
                edits.append(
                    {"action_type": "keep", "params": {"start": start_time, "end": end_time}}
                )

        # Add cut actions at scene boundaries
        for cut_time in cut_times:
            edits.append({"action_type": "cut", "params": {"time": float(cut_time)}})

        return edits


class PlanningService:
    """
    Main planning service coordinating edit plan generation.
    Refactored from 180-line monolithic function to focused services.
    """

    def __init__(
        self,
        weights_manager: Optional[WeightsManager] = None,
        feedback_repo: Optional[FeedbackRepository] = None,
        feature_extractor: Optional[VideoFeatureExtractor] = None,
        plan_generator: Optional[EditPlanGenerator] = None,
    ):
        self.weights_manager = weights_manager or WeightsManager()
        self.feedback_repo = feedback_repo or FeedbackRepository()
        self.feature_extractor = feature_extractor or VideoFeatureExtractor()
        self.plan_generator = plan_generator or EditPlanGenerator()

    def create_edit_plan(
        self,
        keep_windows: List[Dict],
        scenes: List[Any],
        video_duration: float,
        transcription_result: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Create edit plan from video analysis.

        Args:
            keep_windows: Silence-removed keep windows
            scenes: Scene analysis results
            video_duration: Video duration in seconds
            transcription_result: Optional ASR results

        Returns:
            Edit plan with actions and proof
        """
        # Extract features
        silence_features = self.feature_extractor.extract_silence_features(
            keep_windows, video_duration
        )
        scene_features = self.feature_extractor.extract_scene_features(scenes, video_duration)

        # Get ASR confidence if available
        asr_confidence = 0.0
        if transcription_result:
            asr_confidence = self.feature_extractor.extract_asr_confidence(transcription_result)

        # Get revert rate from feedback
        revert_rate = self.feedback_repo.get_revert_rate()

        # Combine features
        features = [
            silence_features["silence_fraction"],
            scene_features["cut_density"],
            scene_features["avg_shot_length"],
            asr_confidence,
            revert_rate,
        ]

        # Load and save weights (with clamping and rollover)
        weights = self.weights_manager.load_weights()
        weights = self.weights_manager.save_weights(weights)

        # Generate edit plan
        edits = self.plan_generator.generate_plan(keep_windows, scene_features["cut_times"])

        return {
            "edits": edits,
            "proof": {"features": features, "weights": weights},
        }


# Singleton instance
_planning_service: Optional[PlanningService] = None


def get_planning_service() -> PlanningService:
    """Get or create singleton planning service"""
    global _planning_service
    if _planning_service is None:
        _planning_service = PlanningService()
    return _planning_service


@dataclass
class PlanEditsResult:
    """Structured response for edit planning."""

    edits: List[Dict[str, Any]]
    features: List[float]
    weights: List[float]


class PlanningError(AutoResolveException):
    """Raised when media analysis or planning fails."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        *,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            category=ErrorCategory.PROCESSING,
            details=details or {},
            status_code=status_code,
        )


class PlanEditsService:
    """Async-safe service that prepares inputs for PlanningService."""

    def __init__(
        self,
        planning_service: Optional[PlanningService] = None,
        *,
        ffprobe_path: Optional[str] = None,
        ffmpeg_path: Optional[str] = None,
        ffprobe_timeout_s: float = 10.0,
        ffmpeg_timeout_s: float = 20.0,
    ):
        self.planning_service = planning_service or get_planning_service()
        self.ffprobe_path = ffprobe_path or shutil.which("ffprobe") or "ffprobe"
        self.ffmpeg_path = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
        self.ffprobe_timeout_s = ffprobe_timeout_s
        self.ffmpeg_timeout_s = ffmpeg_timeout_s

    async def plan_edits(self, video_path: Path, *, goal: Optional[str] = None) -> PlanEditsResult:
        """Entry point used by the API router."""
        safe_path = self._validate_video_path(video_path)

        duration = await self._probe_duration(safe_path)
        silence_ranges = await self._detect_silence(safe_path)
        scene_cuts = await self._detect_scene_cuts(safe_path)

        keep_windows = self._build_keep_windows(silence_ranges, duration)
        plan = self.planning_service.create_edit_plan(
            keep_windows=keep_windows,
            scenes=scene_cuts,
            video_duration=duration,
            transcription_result=None,
        )

        proof = plan.get("proof", {})
        edits = self._normalise_edits(plan.get("edits", []))
        return PlanEditsResult(
            edits=edits,
            features=list(proof.get("features", [])),
            weights=list(proof.get("weights", [])),
        )

    def _validate_video_path(self, video_path: Path) -> Path:
        candidate = video_path.expanduser().resolve()
        if not candidate.exists() or not candidate.is_file():
            raise PlanningError("Valid video_path required in context", status_code=400)
        return candidate

    async def _probe_duration(self, video_path: Path) -> float:
        cmd = [
            self.ffprobe_path,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ]
        completed = await self._run_subprocess(cmd, timeout=self.ffprobe_timeout_s, check=True)
        payload = json.loads(completed.stdout or "{}")
        try:
            duration = float(payload["format"]["duration"])
        except (KeyError, ValueError, TypeError) as exc:
            raise PlanningError(
                "Could not read media duration",
                status_code=422,
                details={"payload": payload},
            ) from exc
        return max(duration, 0.0)

    async def _detect_silence(self, video_path: Path) -> List[Dict[str, float]]:
        cmd = [
            self.ffmpeg_path,
            "-i",
            str(video_path),
            "-af",
            "silencedetect=noise=-40dB:d=0.3",
            "-f",
            "null",
            "-",
        ]
        completed = await self._run_subprocess(cmd, timeout=self.ffmpeg_timeout_s, check=False)
        output = completed.stderr or completed.stdout or ""
        return self._parse_silence_ranges(output)

    async def _detect_scene_cuts(self, video_path: Path) -> List[float]:
        cmd = [
            self.ffmpeg_path,
            "-i",
            str(video_path),
            "-vf",
            "select=gt(scene\\,0.25),showinfo",
            "-f",
            "null",
            "-",
        ]
        completed = await self._run_subprocess(cmd, timeout=self.ffmpeg_timeout_s, check=False)
        output = completed.stderr or completed.stdout or ""
        return self._parse_scene_cuts(output)

    async def _run_subprocess(
        self, cmd: Sequence[str], *, timeout: float, check: bool
    ) -> subprocess.CompletedProcess[str]:
        async def _runner() -> subprocess.CompletedProcess[str]:
            def _execute() -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=check,
                )

            return await asyncio.to_thread(_execute)

        try:
            completed = await _runner()
        except subprocess.TimeoutExpired as exc:
            raise PlanningError(
                f"{cmd[0]} timed out after {timeout}s",
                status_code=504,
                details={"command": cmd},
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise PlanningError(
                f"{cmd[0]} failed",
                status_code=422,
                details={
                    "command": cmd,
                    "returncode": exc.returncode,
                    "stderr": (exc.stderr or "").strip()[:200],
                },
            ) from exc
        except FileNotFoundError as exc:
            raise PlanningError(
                f"{cmd[0]} is not available on the system path",
                status_code=500,
                details={"command": cmd},
            ) from exc
        return completed

    def _parse_silence_ranges(self, output: str) -> List[Dict[str, float]]:
        ranges: List[Dict[str, float]] = []
        for line in output.splitlines():
            if "silence_start:" in line:
                try:
                    start = float(line.split("silence_start:")[1].strip())
                    ranges.append({"start": start})
                except ValueError:
                    continue
            elif "silence_end:" in line and ranges:
                try:
                    end_segment = line.split("silence_end:")[1]
                    end_str = end_segment.split("|")[0].strip()
                    ranges[-1]["end"] = float(end_str)
                except ValueError:
                    continue
        return [segment for segment in ranges if "start" in segment]

    def _parse_scene_cuts(self, output: str) -> List[float]:
        cuts: List[float] = []
        for line in output.splitlines():
            if "pts_time:" in line:
                try:
                    cuts.append(float(line.split("pts_time:")[1].split()[0]))
                except ValueError:
                    continue
        return sorted(cuts)

    def _build_keep_windows(
        self, silence_ranges: List[Dict[str, float]], duration: float
    ) -> List[Dict[str, float]]:
        if duration <= 0:
            return []

        # Normalise silence ranges and clamp to duration.
        cleaned: List[Dict[str, float]] = []
        for segment in silence_ranges:
            start = max(0.0, float(segment.get("start", 0.0)))
            end = float(segment.get("end", duration))
            if end <= start:
                continue
            cleaned.append({"start": start, "end": min(end, duration)})

        cleaned.sort(key=lambda item: item["start"])

        keep_windows: List[Dict[str, float]] = []
        cursor = 0.0
        for segment in cleaned:
            start = segment["start"]
            end = segment["end"]
            if start > cursor:
                keep_windows.append({"start": cursor, "end": start})
            cursor = max(cursor, end)

        if cursor < duration:
            keep_windows.append({"start": cursor, "end": duration})

        return keep_windows

    def _normalise_edits(self, edits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalised: List[Dict[str, Any]] = []
        trim_count = 0

        for edit in edits:
            action_type = edit.get("action_type")
            params = edit.get("params", {})

            if action_type == "keep":
                start = params.get("start")
                end = params.get("end")
                if start is None or end is None:
                    continue
                if trim_count >= 5:
                    continue
                trim_count += 1
                normalised.append(
                    {"action_type": "trim", "params": {"start": float(start), "end": float(end)}}
                )
            else:
                normalised.append(edit)

        return normalised
