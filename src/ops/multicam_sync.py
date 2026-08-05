"""
Multi-Camera Synchronization - Professional audio-based sync
Enterprise-grade multi-cam alignment using audio correlation

Analyzes audio from multiple camera angles to:
- Extract audio fingerprints/waveforms
- Calculate precise time offsets using cross-correlation
- Sync clips on Resolve timeline
- Create multi-track timelines with aligned cameras
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config.features import get_config

logger = logging.getLogger(__name__)


@dataclass
class CameraClip:
    """Represents a camera angle clip"""

    file_path: str
    camera_name: str
    audio_data: Optional[np.ndarray] = None
    sample_rate: Optional[int] = None
    duration: Optional[float] = None
    offset: float = 0.0  # Sync offset in seconds


@dataclass
class SyncResult:
    """Result of multi-cam synchronization"""

    clips: List[CameraClip]
    reference_clip: CameraClip
    sync_confidence: float  # 0.0 to 1.0
    total_duration: float
    sample_rate: int


class MultiCamSyncError(Exception):
    """Raised when multi-cam sync fails"""

    pass


class MultiCamSync:
    """
    Professional multi-camera synchronization using audio correlation.

    Uses scipy's signal processing to find precise time offsets
    between camera angles based on their audio tracks.

    Example:
        >>> syncer = MultiCamSync()
        >>> clips = [
        ...     CameraClip("cam1.mp4", "Camera 1"),
        ...     CameraClip("cam2.mp4", "Camera 2"),
        ...     CameraClip("cam3.mp4", "Camera 3")
        ... ]
        >>> result = syncer.sync_clips(clips)
        >>> syncer.create_multicam_timeline(result, timeline)
    """

    def __init__(self, config=None):
        """
        Initialize multi-cam syncer.

        Args:
            config: Optional MultiCamConfig instance
        """
        self.config = config or get_config().multicam

        # Validate dependencies
        self._available = False
        try:
            import librosa
            import scipy.signal

            self.scipy = scipy
            self.librosa = librosa
            self._available = True
            logger.info("Multi-cam sync available (scipy + librosa)")
        except ImportError as e:
            logger.warning(
                f"Multi-cam sync not available: {e}. " "Install with: pip install scipy librosa"
            )
            self.scipy = None
            self.librosa = None

    def is_available(self) -> bool:
        """
        Check if multi-cam sync is available.

        Returns:
            True if scipy and librosa are installed
        """
        return self._available

    def extract_audio_fingerprint(
        self, video_path: str, max_duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Extract audio waveform from video file.

        Args:
            video_path: Path to video file
            max_duration: Maximum duration to extract (None = full file)

        Returns:
            Tuple of (audio_data, sample_rate)

        Raises:
            MultiCamSyncError: If extraction fails
        """
        if not self.is_available():
            raise MultiCamSyncError("Multi-cam sync not available. Install scipy and librosa.")

        video_file = Path(video_path)
        if not video_file.exists():
            raise MultiCamSyncError(f"Video file not found: {video_path}")

        try:
            logger.info(f"Extracting audio from {video_file.name}...")

            # Extract wav using ffmpeg and read via wave + numpy (zero dependency)
            import tempfile, subprocess, os
            from src.ops.silence import _read_wav_mono_float32

            tmp_wav_fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="autoresolve_sync_")
            os.close(tmp_wav_fd)
            try:
                cmd = ["ffmpeg", "-i", str(video_file), "-ac", "1", "-ar", str(self.config.audio_sample_rate or 22050), "-f", "wav", "-y", tmp_wav]
                if max_duration:
                    cmd.extend(["-t", str(max_duration)])
                res = subprocess.run(cmd, capture_output=True, timeout=30)
                if res.returncode == 0 and os.path.exists(tmp_wav):
                    sr, y = _read_wav_mono_float32(tmp_wav)
                    duration = len(y) / sr
                    logger.debug(f"Extracted {duration:.2f}s of audio at {sr}Hz ({len(y)} samples)")
                    return y, sr
            finally:
                if os.path.exists(tmp_wav):
                    try:
                        os.remove(tmp_wav)
                    except Exception:
                        pass

            # Fallback to librosa
            if self.librosa:
                y, sr = self.librosa.load(
                    str(video_file),
                    sr=self.config.audio_sample_rate,
                    duration=max_duration,
                    mono=True,
                )
                return y, sr

            raise RuntimeError("Could not extract audio")

        except Exception as e:
            logger.error(f"Failed to extract audio: {e}")
            raise MultiCamSyncError(f"Audio extraction failed: {e}") from e


    def calculate_offset(
        self, reference_audio: np.ndarray, target_audio: np.ndarray, sample_rate: int
    ) -> Tuple[float, float]:
        """
        Calculate time offset between two audio tracks.

        Args:
            reference_audio: Reference audio waveform
            target_audio: Target audio waveform to align
            sample_rate: Audio sample rate

        Returns:
            Tuple of (offset_seconds, correlation_confidence)

        Raises:
            MultiCamSyncError: If calculation fails
        """
        if not self.is_available():
            raise MultiCamSyncError("Multi-cam sync not available")

        try:
            # Ensure arrays are 1D
            reference_audio = reference_audio.flatten()
            target_audio = target_audio.flatten()

            # Limit search range
            max_offset_samples = int(self.config.max_offset * sample_rate)

            # Use shorter audio as template for correlation
            if len(target_audio) < len(reference_audio):
                # Target is shorter - search within reference
                correlation = self.scipy.signal.correlate(
                    reference_audio, target_audio, mode="valid"
                )
                # Adjust for 'valid' mode
                offset_samples = np.argmax(correlation)
            else:
                # Reference is shorter or equal - use full correlation
                correlation = self.scipy.signal.correlate(
                    target_audio, reference_audio, mode="same"
                )
                # Find peak
                center = len(correlation) // 2
                search_start = max(0, center - max_offset_samples)
                search_end = min(len(correlation), center + max_offset_samples)

                search_region = correlation[search_start:search_end]
                peak_idx = np.argmax(search_region)
                offset_samples = search_start + peak_idx - center

            # Convert samples to seconds
            offset_seconds = offset_samples / sample_rate

            # Calculate confidence (normalized correlation peak)
            max_corr = np.max(correlation)
            mean_corr = np.mean(correlation)
            std_corr = np.std(correlation)

            if std_corr > 0:
                confidence = min((max_corr - mean_corr) / std_corr / 10.0, 1.0)
            else:
                confidence = 0.5

            logger.debug(
                f"Calculated offset: {offset_seconds:.3f}s " f"(confidence: {confidence:.2f})"
            )

            return offset_seconds, confidence

        except Exception as e:
            logger.error(f"Failed to calculate offset: {e}")
            raise MultiCamSyncError(f"Offset calculation failed: {e}") from e

    def sync_clips(self, clips: List[CameraClip], reference_index: int = 0) -> SyncResult:
        """
        Synchronize multiple camera clips.

        Args:
            clips: List of CameraClip objects
            reference_index: Index of reference clip (default: 0)

        Returns:
            SyncResult with calculated offsets

        Raises:
            MultiCamSyncError: If sync fails
        """
        if not clips:
            raise MultiCamSyncError("No clips provided")

        if not 0 <= reference_index < len(clips):
            raise MultiCamSyncError(f"Invalid reference index: {reference_index}")

        logger.info(
            f"Syncing {len(clips)} camera clips "
            f"(reference: {clips[reference_index].camera_name})"
        )

        # Extract audio from all clips
        for clip in clips:
            if clip.audio_data is None:
                audio, sr = self.extract_audio_fingerprint(clip.file_path)
                clip.audio_data = audio
                clip.sample_rate = sr
                clip.duration = len(audio) / sr

        # Reference clip
        ref_clip = clips[reference_index]
        ref_clip.offset = 0.0  # Reference has no offset

        confidences = []

        # Calculate offsets for other clips
        for i, clip in enumerate(clips):
            if i == reference_index:
                continue

            # Calculate offset
            offset, confidence = self.calculate_offset(
                ref_clip.audio_data, clip.audio_data, ref_clip.sample_rate
            )

            clip.offset = offset
            confidences.append(confidence)

            logger.info(
                f"  {clip.camera_name}: offset={offset:.3f}s, " f"confidence={confidence:.2f}"
            )

        # Calculate overall confidence
        avg_confidence = np.mean(confidences) if confidences else 1.0

        # Calculate total duration (longest clip + offset)
        max_end = max(clip.duration + abs(clip.offset) for clip in clips)

        result = SyncResult(
            clips=clips,
            reference_clip=ref_clip,
            sync_confidence=avg_confidence,
            total_duration=max_end,
            sample_rate=ref_clip.sample_rate,
        )

        logger.info(
            f"Sync complete: {len(clips)} clips, "
            f"confidence={avg_confidence:.2f}, "
            f"duration={max_end:.1f}s"
        )

        return result

    def create_multicam_timeline(
        self, sync_result: SyncResult, resolve_remote=None, timeline_name: str = "Multi-Cam"
    ) -> Any:
        """
        Create synced multi-cam timeline in Resolve using direct API or MCP client.
        """
        # Try MCP client if resolve_remote is not connected
        if not resolve_remote or not getattr(resolve_remote, "connected", False):
            try:
                from src.ops.resolve_mcp_client import get_resolve_mcp_client
                client = get_resolve_mcp_client()
                if client and client.is_running and client.is_resolve_running():
                    # Create empty timeline
                    t_res = client.create_timeline(timeline_name)
                    # Import media
                    file_paths = [c.file_path for c in sync_result.clips]
                    client.import_media(file_paths)
                    # Append clips with offsets
                    clip_infos = []
                    for idx, clip in enumerate(sync_result.clips, start=1):
                        clip_infos.append({
                            "mediaPoolItem": clip.file_path,
                            "trackIndex": idx,
                            "recordFrame": int(abs(clip.offset) * 30.0),
                        })
                    client.append_to_timeline(clip_infos)
                    logger.info(f"Created multicam timeline '{timeline_name}' via MCP")
                    return t_res
            except Exception as e:
                logger.warning(f"MCP multicam creation fallback: {e}")

        if not resolve_remote or not getattr(resolve_remote, "connected", False):
            raise MultiCamSyncError("Not connected to Resolve")


        try:
            # Create timeline
            timeline = resolve_remote.create_timeline(
                name=timeline_name,
                frame_rate=30.0,  # Standard frame rate
                resolution=(1920, 1080),
            )

            logger.info(f"Creating multi-cam timeline: {timeline_name}")

            # Get media pool
            media_pool = resolve_remote.current_project.GetMediaPool()

            # Import all clips
            media_items = []
            for clip in sync_result.clips:
                items = media_pool.ImportMedia([clip.file_path])
                if items:
                    media_items.append((clip, items[0]))
                else:
                    logger.warning(f"Failed to import: {clip.file_path}")

            # Add clips to timeline on separate tracks
            for track_idx, (clip, media_item) in enumerate(media_items, start=1):
                # Calculate start frame based on offset
                frame_rate = 30.0  # Match timeline frame rate
                start_frame = int(abs(clip.offset) * frame_rate)

                # Prepare clip data
                clip_data = {
                    "mediaPoolItem": media_item,
                    "startFrame": 0,
                    "endFrame": int(clip.duration * frame_rate),
                    "trackIndex": track_idx,
                    "recordFrame": start_frame,  # Offset position
                }

                # Add to timeline
                result = media_pool.AppendToTimeline([clip_data])

                if result:
                    logger.info(
                        f"  Added {clip.camera_name} to track {track_idx} "
                        f"(offset: {clip.offset:.3f}s)"
                    )
                else:
                    logger.warning(f"  Failed to add {clip.camera_name}")

            # Add sync markers
            self._add_sync_markers(timeline, sync_result)

            logger.info(f"Multi-cam timeline created with {len(media_items)} tracks")

            return timeline

        except Exception as e:
            logger.error(f"Failed to create multi-cam timeline: {e}")
            raise MultiCamSyncError(f"Timeline creation failed: {e}") from e

    def _add_sync_markers(self, timeline, sync_result: SyncResult):
        """
        Add markers showing sync points.

        Args:
            timeline: Resolve timeline object
            sync_result: SyncResult with sync info
        """
        try:
            frame_rate = float(timeline.GetSetting("timelineFrameRate"))

            # Add marker at reference point
            ref_frame = int(abs(sync_result.reference_clip.offset) * frame_rate)
            timeline.AddMarker(
                ref_frame,
                "Green",
                f"Sync Point ({sync_result.reference_clip.camera_name})",
                f"Reference camera - Confidence: {sync_result.sync_confidence:.2f}",
                1,
            )

            # Add markers for each synced clip
            for clip in sync_result.clips:
                if clip == sync_result.reference_clip:
                    continue

                frame = int(abs(clip.offset) * frame_rate)
                timeline.AddMarker(
                    frame,
                    "Blue",
                    f"Sync: {clip.camera_name}",
                    f"Offset: {clip.offset:.3f}s",
                    1,
                )

            logger.debug("Added sync markers to timeline")

        except Exception as e:
            logger.warning(f"Failed to add sync markers: {e}")

    def export_sync_data(self, sync_result: SyncResult) -> Dict[str, Any]:
        """
        Export sync data as dictionary.

        Args:
            sync_result: SyncResult to export

        Returns:
            Dictionary with sync information
        """
        return {
            "reference_camera": sync_result.reference_clip.camera_name,
            "total_duration": sync_result.total_duration,
            "sync_confidence": sync_result.sync_confidence,
            "sample_rate": sync_result.sample_rate,
            "cameras": [
                {
                    "name": clip.camera_name,
                    "file": clip.file_path,
                    "offset": clip.offset,
                    "duration": clip.duration,
                }
                for clip in sync_result.clips
            ],
        }

    def import_sync_data(self, sync_data: Dict[str, Any]) -> SyncResult:
        """
        Import sync data from dictionary.

        Args:
            sync_data: Dictionary with sync information

        Returns:
            SyncResult reconstructed from data

        Raises:
            MultiCamSyncError: If import fails
        """
        try:
            clips = []
            reference_clip = None

            for cam_data in sync_data["cameras"]:
                clip = CameraClip(
                    file_path=cam_data["file"],
                    camera_name=cam_data["name"],
                    offset=cam_data["offset"],
                    duration=cam_data["duration"],
                )
                clips.append(clip)

                if cam_data["name"] == sync_data["reference_camera"]:
                    reference_clip = clip

            if not reference_clip:
                raise MultiCamSyncError("Reference camera not found in sync data")

            return SyncResult(
                clips=clips,
                reference_clip=reference_clip,
                sync_confidence=sync_data["sync_confidence"],
                total_duration=sync_data["total_duration"],
                sample_rate=sync_data["sample_rate"],
            )

        except Exception as e:
            logger.error(f"Failed to import sync data: {e}")
            raise MultiCamSyncError(f"Sync data import failed: {e}") from e

    def __repr__(self) -> str:
        status = "available" if self.is_available() else "unavailable"
        return f"<MultiCamSync {status}>"
