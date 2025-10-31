"""
Export Service - Factory pattern for timeline export formats
Follows SRP, Factory Pattern, Strategy Pattern, and dependency injection
"""

import os
import xml.sax.saxutils as xss
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

from fastapi import HTTPException

logger = logging.getLogger(__name__)


class TimelineExporter(ABC):
    """Abstract base class for timeline exporters"""

    @abstractmethod
    def export(
        self, timeline_data: List[Dict[str, Any]], output_path: Path, **kwargs
    ) -> Dict[str, Any]:
        """Export timeline to format"""
        pass

    @abstractmethod
    def get_file_extension(self) -> str:
        """Get file extension for this format"""
        pass


class EDLExporter(TimelineExporter):
    """Export Decision List (EDL) exporter"""

    def get_file_extension(self) -> str:
        return ".edl"

    def export(
        self, timeline_data: List[Dict[str, Any]], output_path: Path, **kwargs
    ) -> Dict[str, Any]:
        """
        Export timeline as EDL format.

        Args:
            timeline_data: List of timeline clips
            output_path: Output file path
            **kwargs: Additional options (fps, max_clips, max_duration)

        Returns:
            Export result dictionary
        """
        fps = int(kwargs.get("fps", 30))
        max_clips = int(kwargs.get("max_clips", 5000))
        max_duration_seconds = float(kwargs.get("max_duration", 6 * 60 * 60))  # 6 hours

        # Validate FPS
        fps = self._clamp_fps(fps)

        try:
            with open(output_path, "w", encoding="utf-8") as file:
                self._write_edl_header(file)
                clips_written = self._write_edl_clips(
                    file, timeline_data, fps, max_clips, max_duration_seconds
                )

            logger.info(f"Exported {clips_written} clips to EDL: {output_path}")

            return {
                "status": "success",
                "format": "edl",
                "path": str(output_path),
                "clips_exported": clips_written,
                "fps": fps,
            }

        except Exception as e:
            logger.error(f"EDL export failed: {e}")
            raise HTTPException(status_code=500, detail=f"EDL export failed: {e}")

    def _clamp_fps(self, fps: int) -> int:
        """Clamp FPS to reasonable range"""
        if fps < 24:
            return 24
        if fps > 60:
            return 60
        return fps

    def _write_edl_header(self, file) -> None:
        """Write EDL header"""
        file.write("TITLE: AutoResolve Timeline\n\n")
        file.write("FCM: NON-DROP FRAME\n\n")

    def _write_edl_clips(
        self,
        file,
        timeline_data: List[Dict[str, Any]],
        fps: int,
        max_clips: int,
        max_duration: float,
    ) -> int:
        """Write EDL clips, return count written"""
        clips_written = 0
        total_duration = 0.0

        for index, clip in enumerate(timeline_data, 1):
            start_time = float(clip.get("start", 0.0))
            end_time = float(
                clip.get("end", start_time + float(clip.get("duration", 0.0)))
            )

            if end_time <= start_time:
                continue

            clip_duration = end_time - start_time
            total_duration += clip_duration

            if clips_written >= max_clips or total_duration > max_duration:
                logger.warning(f"Reached EDL limit: {clips_written} clips or {total_duration}s duration")
                break

            edl_line = self._format_edl_line(index, start_time, end_time, fps)
            file.write(edl_line)
            clips_written += 1

        return clips_written

    def _format_edl_line(
        self, event_number: int, start_time: float, end_time: float, fps: int
    ) -> str:
        """Format single EDL event line"""
        start_tc = self._seconds_to_timecode(start_time, fps)
        end_tc = self._seconds_to_timecode(end_time, fps)

        return (
            f"{event_number:03d}  AX       V     C        "
            f"00:00:00:00 00:00:00:00 {start_tc} {end_tc}\n"
        )

    def _seconds_to_timecode(self, seconds: float, fps: int) -> str:
        """Convert seconds to SMPTE timecode"""
        if seconds < 0:
            seconds = 0.0

        total_frames = int(round(seconds * fps))
        hours = (total_frames // (fps * 3600)) % 24
        minutes = (total_frames // (fps * 60)) % 60
        secs = (total_frames // fps) % 60
        frames = total_frames % fps

        return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


class FCPXMLExporter(TimelineExporter):
    """Final Cut Pro XML (FCPXML) exporter"""

    def get_file_extension(self) -> str:
        return ".fcpxml"

    def export(
        self, timeline_data: List[Dict[str, Any]], output_path: Path, **kwargs
    ) -> Dict[str, Any]:
        """
        Export timeline as FCPXML format.

        Args:
            timeline_data: List of timeline clips
            output_path: Output file path
            **kwargs: Additional options (project_name)

        Returns:
            Export result dictionary
        """
        project_name = kwargs.get("project_name", "AutoResolve Timeline")

        try:
            with open(output_path, "w", encoding="utf-8") as file:
                self._write_fcpxml_header(file)
                self._write_fcpxml_body(file, timeline_data, project_name)
                self._write_fcpxml_footer(file)

            logger.info(f"Exported {len(timeline_data)} clips to FCPXML: {output_path}")

            return {
                "status": "success",
                "format": "fcpxml",
                "path": str(output_path),
                "clips_exported": len(timeline_data),
            }

        except Exception as e:
            logger.error(f"FCPXML export failed: {e}")
            raise HTTPException(status_code=500, detail=f"FCPXML export failed: {e}")

    def _write_fcpxml_header(self, file) -> None:
        """Write FCPXML header"""
        file.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        file.write('<fcpxml version="1.8">\n')
        file.write("  <resources></resources>\n")
        file.write("  <library>\n")

    def _write_fcpxml_body(
        self, file, timeline_data: List[Dict[str, Any]], project_name: str
    ) -> None:
        """Write FCPXML project body"""
        safe_project_name = xss.escape(project_name)
        file.write(f'    <event name="{safe_project_name}">\n')
        file.write(f'      <project name="{safe_project_name}">\n')
        file.write("        <sequence>\n")
        file.write("          <spine>\n")

        for clip in timeline_data:
            self._write_fcpxml_clip(file, clip)

        file.write("          </spine>\n")
        file.write("        </sequence>\n")
        file.write("      </project>\n")
        file.write("    </event>\n")

    def _write_fcpxml_clip(self, file, clip: Dict[str, Any]) -> None:
        """Write single FCPXML clip"""
        start_time = float(clip.get("start", 0.0))
        end_time = float(clip.get("end", start_time + float(clip.get("duration", 0.0))))
        duration = max(0.0, end_time - start_time)
        clip_name = xss.escape(str(clip.get("id", "clip")))

        file.write(
            f'            <clip name="{clip_name}" '
            f'offset="{start_time}s" duration="{duration}s"/>\n'
        )

    def _write_fcpxml_footer(self, file) -> None:
        """Write FCPXML footer"""
        file.write("  </library>\n")
        file.write("</fcpxml>\n")


class JSONExporter(TimelineExporter):
    """JSON timeline exporter"""

    def get_file_extension(self) -> str:
        return ".json"

    def export(
        self, timeline_data: List[Dict[str, Any]], output_path: Path, **kwargs
    ) -> Dict[str, Any]:
        """Export timeline as JSON"""
        import json

        try:
            export_data = {
                "version": "1.0",
                "exported_at": datetime.now().isoformat(),
                "clips": timeline_data,
                "metadata": kwargs.get("metadata", {}),
            }

            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(export_data, file, indent=2)

            logger.info(f"Exported {len(timeline_data)} clips to JSON: {output_path}")

            return {
                "status": "success",
                "format": "json",
                "path": str(output_path),
                "clips_exported": len(timeline_data),
            }

        except Exception as e:
            logger.error(f"JSON export failed: {e}")
            raise HTTPException(status_code=500, detail=f"JSON export failed: {e}")


class ExportServiceFactory:
    """Factory for creating timeline exporters"""

    _exporters = {
        "edl": EDLExporter,
        "fcpxml": FCPXMLExporter,
        "json": JSONExporter,
    }

    @classmethod
    def create_exporter(cls, format_name: str) -> TimelineExporter:
        """
        Create exporter for specified format.

        Args:
            format_name: Export format (edl, fcpxml, json)

        Returns:
            TimelineExporter instance

        Raises:
            ValueError: If format not supported
        """
        exporter_class = cls._exporters.get(format_name.lower())
        if not exporter_class:
            supported = ", ".join(cls._exporters.keys())
            raise ValueError(
                f"Unsupported export format: {format_name}. Supported: {supported}"
            )

        return exporter_class()

    @classmethod
    def register_exporter(cls, format_name: str, exporter_class: type) -> None:
        """Register custom exporter"""
        cls._exporters[format_name.lower()] = exporter_class
        logger.info(f"Registered custom exporter: {format_name}")

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """Get list of supported export formats"""
        return list(cls._exporters.keys())


class ExportService:
    """
    Main export service coordinating timeline exports.
    Uses Factory pattern for format selection.
    """

    def __init__(self, export_dir: Optional[Path] = None):
        self.export_dir = export_dir or self._get_default_export_dir()
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def _get_default_export_dir(self) -> Path:
        """Get default export directory"""
        base_dir = Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()
        return Path(os.getenv("EXPORT_DIR", str(base_dir / "exports")))

    def export_timeline(
        self,
        timeline_data: List[Dict[str, Any]],
        format_name: str,
        filename: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Export timeline to specified format.

        Args:
            timeline_data: List of timeline clips
            format_name: Export format (edl, fcpxml, json)
            filename: Optional custom filename (without extension)
            **kwargs: Format-specific options

        Returns:
            Export result dictionary

        Raises:
            ValueError: If format not supported
            HTTPException: If export fails
        """
        # Create exporter
        exporter = ExportServiceFactory.create_exporter(format_name)

        # Generate output path
        if not filename:
            timestamp = int(datetime.now().timestamp())
            filename = f"timeline_{timestamp}"

        output_path = self.export_dir / f"{filename}{exporter.get_file_extension()}"

        # Ensure path is within export directory (security)
        output_path = output_path.resolve()
        if self.export_dir not in output_path.parents:
            raise HTTPException(
                status_code=400, detail="Invalid export path: path traversal detected"
            )

        # Perform export
        result = exporter.export(timeline_data, output_path, **kwargs)
        result["filename"] = output_path.name

        return result

    def get_supported_formats(self) -> List[str]:
        """Get list of supported export formats"""
        return ExportServiceFactory.get_supported_formats()


# Singleton instance for application-wide use
_export_service: Optional[ExportService] = None


def get_export_service() -> ExportService:
    """
    Get or create singleton export service.
    Suitable for FastAPI dependency injection.
    """
    global _export_service
    if _export_service is None:
        _export_service = ExportService()
    return _export_service

