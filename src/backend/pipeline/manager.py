"""Pipeline orchestration utilities for AutoResolve backend."""

from __future__ import annotations

import asyncio
import atexit
import functools
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:  # pragma: no cover - only for type checking
    from src.broll.selector import BrollSelector
    from src.director.creative_director import analyze_video
    from src.ops.silence import SilenceRemover

logger = logging.getLogger(__name__)


class ProgressTracker:
    """Utility for tracking cross-stage progress with weighted phases."""

    def __init__(self, total_duration: float, task_id: str):
        """Initialise tracker for a specific task."""
        self.total_duration = total_duration
        self.task_id = task_id
        self.stages = {
            "silence_detection": 0.30,
            "director_analysis": 0.30,
            "broll_selection": 0.20,
            "timeline_generation": 0.15,
            "finalization": 0.05,
        }
        # Pre-compute ordered stages and their prefix weights so lookups stay O(1).
        self._stage_order = tuple(self.stages)
        self._stage_prefix: Dict[str, float] = {}
        prefix_weight = 0.0
        for stage_name in self._stage_order:
            self._stage_prefix[stage_name] = prefix_weight
            prefix_weight += self.stages[stage_name]

        self.current_stage: Optional[str] = None
        self.stage_progress = 0.0

    def set_stage(self, stage: str) -> None:
        """Set the current stage and initialise its base progress."""
        self.current_stage = stage
        self.stage_progress = self._stage_prefix.get(stage, 0.0)

    def update_stage(self, stage: str, completion: float) -> float:
        """Update stage completion and return overall progress (0-1)."""
        if stage != self.current_stage:
            self.set_stage(stage)

        stage_weight = self.stages.get(stage)
        if stage_weight is not None:
            overall_progress = self.stage_progress + (completion * stage_weight)
            return min(1.0, overall_progress)
        return 0.0


_CPU_POOL: Optional[ThreadPoolExecutor] = None


def _get_cpu_pool() -> ThreadPoolExecutor:
    """Return (and lazily create) the shared CPU-bound executor."""
    global _CPU_POOL
    if _CPU_POOL is None:
        _CPU_POOL = ThreadPoolExecutor(max_workers=int(os.getenv("PIPELINE_CPU_WORKERS", "4")))
        atexit.register(_CPU_POOL.shutdown, wait=False)
    return _CPU_POOL


class PipelineManager:
    """Coordinates pipeline stages for video processing."""

    def __init__(
        self,
        state: Any,
        broadcast_callback: Callable[[Dict[str, Any]], asyncio.Future | asyncio.Task | Any],
        *,
        silence_remover: Optional["SilenceRemover"] = None,
        director_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        broll_selector: Optional["BrollSelector"] = None,
    ) -> None:
        if silence_remover is None:
            from src.ops.silence import SilenceRemover  # Local import for lighter startup

            silence_remover = SilenceRemover()
        if director_fn is None:
            from src.director.creative_director import analyze_video as director_default

            director_fn = director_default
        if broll_selector is None:
            from src.broll.selector import BrollSelector  # Lazy import to avoid heavy init in tests

            broll_selector = BrollSelector()

        self.silence_remover = silence_remover
        self.analyze_director = director_fn
        self.broll_selector = broll_selector
        self.state = state
        self.broadcast_callback = broadcast_callback
        self.export_dir = self._ensure_dir("EXPORT_DIR", "exports")

    async def process_video(self, video_path: str, task_id: str) -> Dict[str, Any]:
        """
        Run the full processing pipeline for a given video.

        CRITICAL FIX: Wrapped in comprehensive error handling to prevent crashes.
        """
        try:
            start_time = time.time()
            result: Dict[str, Any] = {
                "video_path": video_path,
                "timestamp": datetime.now().isoformat(),
                "pipeline_version": "3.0.0",
            }

            video_duration = self._probe_duration(video_path)
            tracker = ProgressTracker(video_duration, task_id)

            # Stage 1: Silence detection
            await self._update_progress(
                tracker.update_stage("silence_detection", 0.0),
                task_id,
                "Detecting silence & building keep windows...",
            )

            keep_data = await self.silence_remover.remove_silence_async(video_path)
            keep_windows = keep_data.get("keep_windows", [])
            result["silence_metrics"] = {
                "total_duration": keep_data.get("total_duration", 0),
                "speech_duration": keep_data.get("speech_duration", 0),
                "silence_duration": keep_data.get("silence_duration", 0),
                "processing_time": keep_data.get("processing_time", 0),
            }
            result["cuts"] = keep_data

            await self._update_progress(
                tracker.update_stage("silence_detection", 1.0),
                task_id,
                "Silence detection complete",
            )

            # Stage 2: Director analysis
            await self._update_progress(
                tracker.update_stage("director_analysis", 0.0),
                task_id,
                "Analyzing scenes...",
            )

            if await self._is_cancelled(task_id):
                raise RuntimeError("cancelled")

            director_analysis = await self._run_cpu_task(self.analyze_director, video_path)
            result["scene_changes"] = len(director_analysis.get("scenes", []))
            result["director_analysis"] = director_analysis

            await self._update_progress(
                tracker.update_stage("director_analysis", 1.0),
                task_id,
                "Scene analysis complete",
            )

            # Stage 3: B-roll selection
            await self._update_progress(
                tracker.update_stage("broll_selection", 0.0),
                task_id,
                "Selecting B-roll...",
            )

            if await self._is_cancelled(task_id):
                raise RuntimeError("cancelled")

            selection_data, broll_metrics = await self._run_cpu_task(
                self.broll_selector.select_broll,
                video_path,
                transcript_data=None,
                output_path=None,
            )
            result["broll_selection"] = selection_data
            result["broll_metrics"] = broll_metrics

            await self._update_progress(
                tracker.update_stage("broll_selection", 1.0),
                task_id,
                "B-roll selection complete",
            )

            # Stage 4: Timeline generation
            await self._update_progress(
                tracker.update_stage("timeline_generation", 0.0),
                task_id,
                "Generating timeline...",
            )

            if await self._is_cancelled(task_id):
                raise RuntimeError("cancelled")

            timeline_clips = self._generate_timeline(
                keep_windows,
                director_analysis.get("scenes", []),
                selection_data.get("selections", []) if isinstance(selection_data, dict) else [],
            )
            result["timeline_clips"] = len(timeline_clips)
            result["timeline_data"] = timeline_clips

            await self._update_progress(
                tracker.update_stage("timeline_generation", 1.0),
                task_id,
                "Timeline generation complete",
            )

            # Stage 5: Finalization
            await self._update_progress(
                tracker.update_stage("finalization", 0.0),
                task_id,
                "Finalizing...",
            )

            processing_time = time.time() - start_time
            realtime_factor = video_duration / processing_time if processing_time > 0 else 0
            result["performance"] = {
                "processing_time": round(processing_time, 2),
                "realtime_factor": round(realtime_factor, 0),
                "memory_peak_mb": self._get_memory_usage(),
            }
            result["exports"] = {
                "fcpxml": str(self.export_dir / f"{task_id}.fcpxml"),
                "edl": str(self.export_dir / f"{task_id}.edl"),
                "json": str(self.export_dir / f"{task_id}.json"),
            }

            await self._update_progress(
                tracker.update_stage("finalization", 1.0),
                task_id,
                "Complete!",
            )

            logger.info(
                "Pipeline completed in %.2fs (RTF: %.0fx)",
                processing_time,
                realtime_factor,
            )
            return result
        except RuntimeError as e:
            # Cancellation is expected, re-raise
            if "cancelled" in str(e).lower():
                raise
            # Other runtime errors should be caught and reported
            logger.error(f"Pipeline runtime error for task {task_id}: {e}")
            raise
        except Exception as e:
            # Catch-all for unexpected errors
            logger.error(f"Pipeline processing failed for task {task_id}: {e}", exc_info=True)
            raise RuntimeError(f"Pipeline processing failed: {str(e)}") from e

    async def _run_cpu_task(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a blocking callable on the shared CPU pool."""
        loop = asyncio.get_running_loop()
        bound = functools.partial(func, *args, **kwargs)
        pool = _get_cpu_pool()
        return await loop.run_in_executor(pool, bound)

    async def _update_progress(self, progress: float, task_id: str, message: str) -> None:
        await self.state.tasks.update(
            task_id,
            progress=progress,
            message=message,
            last_update_timestamp=time.time(),
        )
        self.state.progress_rev += 1

        await self._maybe_await(
            self.broadcast_callback(
                {
                    "type": "progress",
                    "task_id": task_id,
                    "progress": progress,
                    "message": message,
                    "generated_at": time.time(),
                    "timestamp": datetime.now().isoformat(),
                }
            )
        )

    async def _maybe_await(self, result: Any) -> None:
        """Await the result if it is awaitable."""
        if asyncio.iscoroutine(result):
            await result

    @staticmethod
    def _ensure_dir(env_key: str, default_subdir: str):
        """Return a directory path, creating it if required."""
        from pathlib import Path

        base = Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()
        path = Path(os.getenv(env_key, str(base / default_subdir)))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _generate_timeline(
        self,
        keep_windows: List[Dict[str, float]],
        scenes: List[Any],
        selections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Create an optimised timeline layout using cached keep windows and selections."""
        from src.backend import get_timeline_optimizer

        speech_segments = [
            (float(w.get("start", 0.0)), float(w.get("end", 0.0)))
            for w in keep_windows
            if float(w.get("end", 0.0)) > float(w.get("start", 0.0))
        ]

        broll_clips: List[Dict[str, Any]] = []
        for sel in selections[:5]:
            sel_clip = sel.get("selected_clip", {})
            seg = sel.get("main_segment_time", [0.0, 0.0])
            broll_clips.append(
                {
                    "id": sel_clip.get("id"),
                    "start_time": float(seg[0]),
                    "end_time": float(seg[1]),
                    "duration": float(sel_clip.get("duration", seg[1] - seg[0])),
                }
            )

        optimizer = get_timeline_optimizer()
        return optimizer.generate_timeline_batch(
            speech_segments=speech_segments,
            broll_clips=broll_clips,
            video_duration=max((seg[1] for seg in speech_segments), default=0.0),
        )

    def _probe_duration(self, video_path: str) -> float:
        """Return media duration in seconds via ffprobe."""
        import json as _json
        import subprocess
        from pathlib import Path

        from src.security.backend_security import CommandInjectionPrevention

        try:
            safe_path = CommandInjectionPrevention.sanitize_path_for_command(Path(video_path))
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                safe_path,
            ]
            if not CommandInjectionPrevention.validate_command_args(cmd):
                logger.error("Command injection attempt detected in ffprobe arguments")
                return 0.0

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                shell=False,
                check=False,
            )

            if result.returncode == 0:
                try:
                    data = _json.loads(result.stdout)
                    return float(data.get("format", {}).get("duration", 0.0) or 0.0)
                except (_json.JSONDecodeError, ValueError, TypeError):
                    logger.warning("Failed to parse ffprobe output for %s", video_path)
        except ValueError as exc:
            logger.error("Path validation failed for ffprobe: %s", exc)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("ffprobe failed for %s: %s", video_path, exc)
        return 0.0

    async def _is_cancelled(self, task_id: str) -> bool:
        """Return True if the current task has a pending cancellation request."""
        task = await self.state.tasks.get(task_id)
        return bool(task and task.get("cancel_requested"))

    def _get_memory_usage(self) -> int:
        """Return current RSS in MB for process, or 0 if unavailable."""
        try:
            import psutil

            process = psutil.Process()
            return int(process.memory_info().rss / 1024 / 1024)
        except Exception:  # pylint: disable=broad-except
            return 0
