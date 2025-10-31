"""
Export Queue Manager - AutoResolve v5.0
REFACTORED: Applied Strategy, Factory, and Repository patterns

Multi-format parallel export system with platform optimization
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ExportStatus(Enum):
    """Export job status"""

    QUEUED = "queued"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    UPLOADING = "uploading"
    UPLOADED = "uploaded"


@dataclass
class ExportPreset:
    """Export preset configuration"""

    name: str
    platform: str
    format: str
    codec: str
    resolution: str
    framerate: float
    bitrate: str
    audio_codec: str
    audio_bitrate: str
    max_duration: Optional[float] = None
    aspect_ratio: Optional[str] = None


@dataclass
class ExportJob:
    """Export job"""

    job_id: str
    timeline_name: str
    preset: ExportPreset
    output_path: Path
    status: ExportStatus
    progress: float = 0.0
    error_message: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    upload_url: Optional[str] = None


class PlatformPresets:
    """
    Platform-specific export presets
    Repository Pattern for preset management
    """

    @staticmethod
    def get_all() -> Dict[str, ExportPreset]:
        """Get all platform presets"""
        return {
            "youtube_1080p": PlatformPresets._youtube_1080p(),
            "youtube_4k": PlatformPresets._youtube_4k(),
            "instagram_reel": PlatformPresets._instagram_reel(),
            "instagram_story": PlatformPresets._instagram_story(),
            "instagram_feed": PlatformPresets._instagram_feed(),
            "tiktok": PlatformPresets._tiktok(),
            "twitter": PlatformPresets._twitter(),
            "linkedin": PlatformPresets._linkedin(),
            "facebook": PlatformPresets._facebook(),
        }

    @staticmethod
    def get_by_platform(platform: str) -> List[ExportPreset]:
        """Get all presets for a specific platform"""
        all_presets = PlatformPresets.get_all()
        return [p for p in all_presets.values() if p.platform == platform.lower()]

    @staticmethod
    def find_default_for_platform(platform: str) -> Optional[str]:
        """Find default preset name for platform"""
        platform_map = {
            "youtube": "youtube_1080p",
            "instagram": "instagram_reel",
            "tiktok": "tiktok",
            "twitter": "twitter",
            "linkedin": "linkedin",
            "facebook": "facebook",
        }
        return platform_map.get(platform.lower())

    @staticmethod
    def _youtube_1080p() -> ExportPreset:
        return ExportPreset(
            name="YouTube 1080p",
            platform="youtube",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="320k",
        )

    @staticmethod
    def _youtube_4k() -> ExportPreset:
        return ExportPreset(
            name="YouTube 4K",
            platform="youtube",
            format="mp4",
            codec="h264",
            resolution="3840x2160",
            framerate=60.0,
            bitrate="50M",
            audio_codec="aac",
            audio_bitrate="320k",
        )

    @staticmethod
    def _instagram_reel() -> ExportPreset:
        return ExportPreset(
            name="Instagram Reel",
            platform="instagram",
            format="mp4",
            codec="h264",
            resolution="1080x1920",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
            max_duration=90.0,
            aspect_ratio="9:16",
        )

    @staticmethod
    def _instagram_story() -> ExportPreset:
        return ExportPreset(
            name="Instagram Story",
            platform="instagram",
            format="mp4",
            codec="h264",
            resolution="1080x1920",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
            max_duration=60.0,
            aspect_ratio="9:16",
        )

    @staticmethod
    def _instagram_feed() -> ExportPreset:
        return ExportPreset(
            name="Instagram Feed",
            platform="instagram",
            format="mp4",
            codec="h264",
            resolution="1080x1080",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
            aspect_ratio="1:1",
        )

    @staticmethod
    def _tiktok() -> ExportPreset:
        return ExportPreset(
            name="TikTok",
            platform="tiktok",
            format="mp4",
            codec="h264",
            resolution="1080x1920",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
            max_duration=180.0,
            aspect_ratio="9:16",
        )

    @staticmethod
    def _twitter() -> ExportPreset:
        return ExportPreset(
            name="Twitter",
            platform="twitter",
            format="mp4",
            codec="h264",
            resolution="1280x720",
            framerate=30.0,
            bitrate="5M",
            audio_codec="aac",
            audio_bitrate="128k",
            max_duration=140.0,
        )

    @staticmethod
    def _linkedin() -> ExportPreset:
        return ExportPreset(
            name="LinkedIn",
            platform="linkedin",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="192k",
            max_duration=600.0,
        )

    @staticmethod
    def _facebook() -> ExportPreset:
        return ExportPreset(
            name="Facebook",
            platform="facebook",
            format="mp4",
            codec="h264",
            resolution="1280x720",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
        )


class ExportSettingsBuilder:
    """
    Build Resolve export settings from preset
    Builder Pattern for complex configuration
    """

    @staticmethod
    def build(preset: ExportPreset, output_path: Path) -> Dict:
        """Build Resolve export settings dictionary"""
        width, height = ExportSettingsBuilder._parse_resolution(preset.resolution)

        return {
            "TargetDir": str(output_path.parent),
            "CustomName": output_path.stem,
            "FormatType": preset.format.upper(),
            "FormatWidth": width,
            "FormatHeight": height,
            "FrameRate": str(preset.framerate),
            "VideoCodec": preset.codec,
            "VideoBitrate": preset.bitrate,
            "AudioCodec": preset.audio_codec,
            "AudioBitrate": preset.audio_bitrate,
        }

    @staticmethod
    def _parse_resolution(resolution: str) -> tuple:
        """Parse resolution string (e.g., '1920x1080') to (width, height)"""
        try:
            width, height = map(int, resolution.split("x"))
            return width, height
        except ValueError:
            logger.error(f"Invalid resolution format: {resolution}")
            return 1920, 1080  # Default fallback


class TimelineResolver:
    """
    Resolve API wrapper for timeline operations
    Repository Pattern for timeline access
    """

    def __init__(self, resolve_api):
        self.resolve = resolve_api

    def find_by_name(self, timeline_name: str):
        """Find timeline by name"""
        project = self._get_current_project()
        if not project:
            return None

        timelines = self._get_all_timelines(project)
        for timeline in timelines:
            if timeline.GetName() == timeline_name:
                return timeline

        return None

    def _get_current_project(self):
        """Get current project"""
        project_manager = self.resolve.GetProjectManager()
        return project_manager.GetCurrentProject() if project_manager else None

    def _get_all_timelines(self, project) -> List:
        """Get all timelines in project"""
        timelines = []
        timeline_count = project.GetTimelineCount()

        for i in range(1, timeline_count + 1):
            timeline = project.GetTimelineByIndex(i)
            if timeline:
                timelines.append(timeline)

        return timelines


class ExportProcessor:
    """
    Process individual export jobs
    Strategy Pattern for export execution
    """

    def __init__(self, timeline_resolver: TimelineResolver):
        self.timeline_resolver = timeline_resolver

    def process(self, job: ExportJob) -> None:
        """Process export job"""
        try:
            job.status = ExportStatus.RENDERING
            job.start_time = time.time()

            timeline = self._get_timeline(job)
            export_settings = ExportSettingsBuilder.build(job.preset, job.output_path)

            self._execute_export(timeline, job, export_settings)
            self._mark_completed(job)

            logger.info(f"Completed export: {job.job_id}")

        except Exception as e:
            self._mark_failed(job, e)

    def _get_timeline(self, job: ExportJob):
        """Get timeline for export"""
        timeline = self.timeline_resolver.find_by_name(job.timeline_name)
        if not timeline:
            raise RuntimeError(f"Timeline not found: {job.timeline_name}")
        return timeline

    def _execute_export(self, timeline, job: ExportJob, settings: Dict) -> None:
        """Execute export (actual Resolve API call)"""
        logger.info(f"Exporting {job.timeline_name} with {job.preset.name}")

        # Actual Resolve API call:
        # timeline.Export(str(job.output_path), settings)

        # Simulate for now
        time.sleep(2)
        job.progress = 100.0

    def _mark_completed(self, job: ExportJob) -> None:
        """Mark job as completed"""
        job.status = ExportStatus.COMPLETED
        job.end_time = time.time()

    def _mark_failed(self, job: ExportJob, error: Exception) -> None:
        """Mark job as failed"""
        logger.error(f"Export failed: {job.job_id}: {error}")
        job.status = ExportStatus.FAILED
        job.error_message = str(error)
        job.end_time = time.time()


class JobRepository:
    """
    Repository for managing job state
    Repository Pattern for job tracking
    """

    def __init__(self):
        self.active: Dict[str, ExportJob] = {}
        self.completed: List[ExportJob] = []
        self.failed: List[ExportJob] = []

    def add_active(self, job: ExportJob) -> None:
        """Add job to active tracking"""
        self.active[job.job_id] = job

    def move_to_completed(self, job: ExportJob) -> None:
        """Move job from active to completed"""
        if job.job_id in self.active:
            del self.active[job.job_id]
        self.completed.append(job)

    def move_to_failed(self, job: ExportJob) -> None:
        """Move job from active to failed"""
        if job.job_id in self.active:
            del self.active[job.job_id]
        self.failed.append(job)

    def find(self, job_id: str) -> Optional[ExportJob]:
        """Find job by ID across all lists"""
        if job_id in self.active:
            return self.active[job_id]

        for job in self.completed:
            if job.job_id == job_id:
                return job

        for job in self.failed:
            if job.job_id == job_id:
                return job

        return None

    def get_stats(self) -> Dict:
        """Get repository statistics"""
        return {
            "active": len(self.active),
            "completed": len(self.completed),
            "failed": len(self.failed),
        }


class ExportQueueManager:
    """
    Multi-format export queue manager
    REFACTORED: Delegation to specialized components
    """

    def __init__(self, resolve_api, max_workers: int = 2):
        self.resolve = resolve_api
        self.max_workers = max_workers

        # Components (Dependency Injection)
        self.presets = PlatformPresets.get_all()
        self.timeline_resolver = TimelineResolver(resolve_api)
        self.processor = ExportProcessor(self.timeline_resolver)
        self.job_repository = JobRepository()

        # Queue and workers
        self.job_queue = queue.Queue()
        self.workers: List[threading.Thread] = []
        self.running = False

    def add_export_job(self, timeline_name: str, preset_name: str, output_path: Path) -> str:
        """Add export job to queue"""
        if preset_name not in self.presets:
            raise ValueError(f"Unknown preset: {preset_name}")

        job = self._create_job(timeline_name, preset_name, output_path)
        self.job_queue.put(job)
        logger.info(f"Added export job: {job.job_id}")

        return job.job_id

    def batch_export(self, timeline_name: str, platforms: List[str], output_dir: Path) -> List[str]:
        """Export timeline for multiple platforms"""
        job_ids = []

        for platform in platforms:
            preset_name = PlatformPresets.find_default_for_platform(platform)
            if preset_name and preset_name in self.presets:
                output_file = self._generate_output_path(timeline_name, preset_name, output_dir)
                job_id = self.add_export_job(timeline_name, preset_name, output_file)
                job_ids.append(job_id)

        logger.info(f"Batched {len(job_ids)} jobs for {timeline_name}")
        return job_ids

    def start(self) -> None:
        """Start export workers"""
        if self.running:
            logger.warning("Export queue already running")
            return

        self.running = True
        self._spawn_workers()
        logger.info(f"Started {self.max_workers} workers")

    def stop(self) -> None:
        """Stop export workers"""
        self.running = False
        self._join_workers()
        logger.info("Stopped export workers")

    def get_status(self, job_id: str) -> Optional[ExportJob]:
        """Get job status"""
        return self.job_repository.find(job_id)

    def get_queue_status(self) -> Dict:
        """Get overall queue status"""
        stats = self.job_repository.get_stats()
        return {
            "queued": self.job_queue.qsize(),
            "active": stats["active"],
            "completed": stats["completed"],
            "failed": stats["failed"],
            "workers": self.max_workers,
            "running": self.running,
        }

    def _create_job(self, timeline_name: str, preset_name: str, output_path: Path) -> ExportJob:
        """Factory method for creating export jobs"""
        preset = self.presets[preset_name]
        job_id = f"job_{int(time.time())}_{preset_name}"

        return ExportJob(
            job_id=job_id,
            timeline_name=timeline_name,
            preset=preset,
            output_path=output_path,
            status=ExportStatus.QUEUED,
        )

    def _generate_output_path(self, timeline_name: str, preset_name: str, output_dir: Path) -> Path:
        """Generate output file path"""
        preset = self.presets[preset_name]
        filename = f"{timeline_name}_{preset_name}.{preset.format}"
        return output_dir / filename

    def _spawn_workers(self) -> None:
        """Spawn worker threads"""
        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker, args=(i,), daemon=True)
            worker.start()
            self.workers.append(worker)

    def _join_workers(self) -> None:
        """Wait for workers to finish"""
        for worker in self.workers:
            worker.join(timeout=5.0)
        self.workers.clear()

    def _worker(self, worker_id: int) -> None:
        """Worker thread for processing exports"""
        logger.info(f"Worker {worker_id} started")

        while self.running:
            job = self._get_next_job()
            if job:
                self._process_job(job)

        logger.info(f"Worker {worker_id} stopped")

    def _get_next_job(self) -> Optional[ExportJob]:
        """Get next job from queue (non-blocking)"""
        try:
            return self.job_queue.get(timeout=1.0)
        except queue.Empty:
            return None

    def _process_job(self, job: ExportJob) -> None:
        """Process a single job"""
        try:
            self.job_repository.add_active(job)
            self.processor.process(job)

            if job.status == ExportStatus.COMPLETED:
                self.job_repository.move_to_completed(job)
            else:
                self.job_repository.move_to_failed(job)

            self.job_queue.task_done()

        except Exception as e:
            logger.error(f"Job processing error: {e}")
            job.status = ExportStatus.FAILED
            job.error_message = str(e)
            self.job_repository.move_to_failed(job)


def quick_multi_platform_export(resolve_api, timeline_name: str, output_dir: Path) -> List[str]:
    """Quick export for major social media platforms"""
    manager = ExportQueueManager(resolve_api)
    platforms = ["youtube", "instagram", "tiktok", "facebook"]
    job_ids = manager.batch_export(timeline_name, platforms, output_dir)
    manager.start()
    return job_ids
