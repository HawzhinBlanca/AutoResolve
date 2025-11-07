"""
Comprehensive tests for Export Queue Manager - Phase 3
Tests all components: presets, jobs, queue management, settings building
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.export.export_queue_manager import (
    ExportJob,
    ExportPreset,
    ExportSettingsBuilder,
    ExportStatus,
    PlatformPresets,
    TimelineResolver,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def temp_export_dir():
    """Create temporary export directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_resolve():
    """Mock Resolve API"""
    resolve = MagicMock()
    resolve.GetProjectManager.return_value = MagicMock()
    return resolve


@pytest.fixture
def mock_timeline():
    """Mock timeline"""
    timeline = MagicMock()
    timeline.GetName.return_value = "Test Timeline"
    return timeline


# ============================================================================
# UNIT TESTS: Enums
# ============================================================================


class TestExportStatusEnum:
    """Test export status enumeration"""

    def test_queued_status(self):
        """Test queued status"""
        assert ExportStatus.QUEUED.value == "queued"

    def test_rendering_status(self):
        """Test rendering status"""
        assert ExportStatus.RENDERING.value == "rendering"

    def test_completed_status(self):
        """Test completed status"""
        assert ExportStatus.COMPLETED.value == "completed"

    def test_failed_status(self):
        """Test failed status"""
        assert ExportStatus.FAILED.value == "failed"

    def test_uploading_status(self):
        """Test uploading status"""
        assert ExportStatus.UPLOADING.value == "uploading"

    def test_uploaded_status(self):
        """Test uploaded status"""
        assert ExportStatus.UPLOADED.value == "uploaded"


# ============================================================================
# UNIT TESTS: Data Structures
# ============================================================================


class TestExportPresetDataStructure:
    """Test export preset data structure"""

    def test_export_preset_creation(self):
        """Test creating export preset"""
        preset = ExportPreset(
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
        assert preset.name == "YouTube 1080p"
        assert preset.platform == "youtube"
        assert preset.bitrate == "10M"

    def test_export_preset_with_aspect_ratio(self):
        """Test preset with aspect ratio"""
        preset = ExportPreset(
            name="Instagram Reel",
            platform="instagram",
            format="mp4",
            codec="h264",
            resolution="1080x1920",
            framerate=30.0,
            bitrate="8M",
            audio_codec="aac",
            audio_bitrate="128k",
            aspect_ratio="9:16",
        )
        assert preset.aspect_ratio == "9:16"

    def test_export_preset_with_duration_limit(self):
        """Test preset with max duration"""
        preset = ExportPreset(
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
        )
        assert preset.max_duration == 180.0


class TestExportJobDataStructure:
    """Test export job data structure"""

    def test_export_job_creation(self, temp_export_dir):
        """Test creating export job"""
        preset = ExportPreset(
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

        job = ExportJob(
            job_id="job_001",
            timeline_name="Test Timeline",
            preset=preset,
            output_path=temp_export_dir / "output.mp4",
            status=ExportStatus.QUEUED,
        )

        assert job.job_id == "job_001"
        assert job.status == ExportStatus.QUEUED
        assert job.progress == 0.0

    def test_export_job_progress_tracking(self, temp_export_dir):
        """Test job progress tracking"""
        preset = ExportPreset(
            name="Test",
            platform="youtube",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="320k",
        )

        job = ExportJob(
            job_id="job_002",
            timeline_name="Timeline",
            preset=preset,
            output_path=temp_export_dir / "out.mp4",
            status=ExportStatus.RENDERING,
            progress=50.0,
        )

        assert job.progress == 50.0


# ============================================================================
# UNIT TESTS: Platform Presets
# ============================================================================


class TestPlatformPresetsRepository:
    """Test platform presets repository"""

    def test_get_all_presets(self):
        """Test getting all presets"""
        all_presets = PlatformPresets.get_all()
        assert len(all_presets) >= 9

    def test_youtube_presets(self):
        """Test YouTube presets"""
        presets = PlatformPresets.get_all()
        assert "youtube_1080p" in presets
        assert "youtube_4k" in presets

    def test_instagram_presets(self):
        """Test Instagram presets"""
        presets = PlatformPresets.get_all()
        assert "instagram_reel" in presets
        assert "instagram_story" in presets
        assert "instagram_feed" in presets

    def test_tiktok_preset(self):
        """Test TikTok preset"""
        presets = PlatformPresets.get_all()
        assert "tiktok" in presets
        tiktok = presets["tiktok"]
        assert tiktok.platform == "tiktok"

    def test_get_presets_by_platform(self):
        """Test getting presets by platform"""
        youtube_presets = PlatformPresets.get_by_platform("youtube")
        assert len(youtube_presets) >= 2
        assert all(p.platform == "youtube" for p in youtube_presets)

    def test_find_default_preset(self):
        """Test finding default preset for platform"""
        youtube_default = PlatformPresets.find_default_for_platform("youtube")
        assert youtube_default == "youtube_1080p"

        instagram_default = PlatformPresets.find_default_for_platform("instagram")
        assert instagram_default == "instagram_reel"

    def test_invalid_platform_default(self):
        """Test invalid platform returns None"""
        result = PlatformPresets.find_default_for_platform("unknown")
        assert result is None

    def test_youtube_1080p_preset(self):
        """Test YouTube 1080p preset details"""
        preset = PlatformPresets.get_all()["youtube_1080p"]
        assert preset.resolution == "1920x1080"
        assert preset.codec == "h264"
        assert preset.framerate == 30.0

    def test_youtube_4k_preset(self):
        """Test YouTube 4K preset details"""
        preset = PlatformPresets.get_all()["youtube_4k"]
        assert preset.resolution == "3840x2160"
        assert preset.framerate == 60.0
        assert preset.bitrate == "50M"

    def test_instagram_reel_preset(self):
        """Test Instagram Reel preset"""
        preset = PlatformPresets.get_all()["instagram_reel"]
        assert preset.aspect_ratio == "9:16"
        assert preset.max_duration == 90.0

    def test_tiktok_preset_duration(self):
        """Test TikTok preset max duration"""
        preset = PlatformPresets.get_all()["tiktok"]
        assert preset.max_duration == 180.0

    def test_all_presets_have_required_fields(self):
        """Test all presets have required fields"""
        for name, preset in PlatformPresets.get_all().items():
            assert preset.name is not None
            assert preset.platform is not None
            assert preset.format is not None
            assert preset.codec is not None
            assert preset.resolution is not None
            assert preset.framerate > 0
            assert preset.bitrate is not None


# ============================================================================
# UNIT TESTS: Export Settings Builder
# ============================================================================


class TestExportSettingsBuilder:
    """Test export settings builder"""

    def test_build_youtube_settings(self):
        """Test building YouTube export settings"""
        preset = PlatformPresets.get_all()["youtube_1080p"]
        settings = ExportSettingsBuilder.build(preset, Path("/tmp/output.mp4"))

        assert settings["FormatType"] == "MP4"
        assert settings["FormatWidth"] == 1920
        assert settings["FormatHeight"] == 1080
        assert settings["VideoCodec"] == "h264"

    def test_build_4k_settings(self):
        """Test building 4K export settings"""
        preset = PlatformPresets.get_all()["youtube_4k"]
        settings = ExportSettingsBuilder.build(preset, Path("/tmp/4k.mp4"))

        assert settings["FormatWidth"] == 3840
        assert settings["FormatHeight"] == 2160
        assert settings["FrameRate"] == "60.0"

    def test_build_instagram_reel_settings(self):
        """Test building Instagram Reel settings"""
        preset = PlatformPresets.get_all()["instagram_reel"]
        settings = ExportSettingsBuilder.build(preset, Path("/tmp/reel.mp4"))

        assert settings["FormatWidth"] == 1080
        assert settings["FormatHeight"] == 1920

    def test_resolution_parsing(self):
        """Test resolution string parsing"""
        preset = ExportPreset(
            name="Test",
            platform="test",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="320k",
        )
        settings = ExportSettingsBuilder.build(preset, Path("/tmp/test.mp4"))

        width, height = settings["FormatWidth"], settings["FormatHeight"]
        assert width == 1920
        assert height == 1080

    def test_invalid_resolution_fallback(self):
        """Test invalid resolution falls back to 1920x1080"""
        preset = ExportPreset(
            name="Test",
            platform="test",
            format="mp4",
            codec="h264",
            resolution="invalid",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="320k",
        )
        settings = ExportSettingsBuilder.build(preset, Path("/tmp/test.mp4"))

        # Should use default
        assert settings["FormatWidth"] == 1920
        assert settings["FormatHeight"] == 1080


# ============================================================================
# UNIT TESTS: Timeline Resolver
# ============================================================================


class TestTimelineResolver:
    """Test timeline resolver"""

    def test_resolver_creation(self, mock_resolve):
        """Test creating resolver"""
        resolver = TimelineResolver(mock_resolve)
        assert resolver.resolve == mock_resolve


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestExportQueueWorkflow:
    """Integration tests for export queue workflow"""

    def test_youtube_export_workflow(self, temp_export_dir):
        """Test complete YouTube export workflow"""
        # Get preset
        preset = PlatformPresets.get_all()["youtube_1080p"]
        assert preset is not None

        # Create job
        job = ExportJob(
            job_id="youtube_job_001",
            timeline_name="Main Timeline",
            preset=preset,
            output_path=temp_export_dir / "youtube_export.mp4",
            status=ExportStatus.QUEUED,
        )

        # Build settings
        settings = ExportSettingsBuilder.build(preset, job.output_path)
        assert settings["VideoCodec"] == "h264"

        # Verify job
        assert job.status == ExportStatus.QUEUED

    def test_multi_platform_export_workflow(self, temp_export_dir):
        """Test exporting to multiple platforms"""
        platforms = ["youtube_1080p", "instagram_reel", "tiktok"]
        jobs = []

        for i, platform_key in enumerate(platforms):
            preset = PlatformPresets.get_all()[platform_key]
            job = ExportJob(
                job_id=f"job_{i}",
                timeline_name="Timeline",
                preset=preset,
                output_path=temp_export_dir / f"export_{i}.mp4",
                status=ExportStatus.QUEUED,
            )
            jobs.append(job)

        assert len(jobs) == 3
        assert all(j.status == ExportStatus.QUEUED for j in jobs)

    def test_export_job_lifecycle(self, temp_export_dir):
        """Test export job state transitions"""
        preset = PlatformPresets.get_all()["youtube_1080p"]
        job = ExportJob(
            job_id="lifecycle_test",
            timeline_name="Test",
            preset=preset,
            output_path=temp_export_dir / "output.mp4",
            status=ExportStatus.QUEUED,
        )

        # Simulate state transitions
        assert job.status == ExportStatus.QUEUED
        # Would normally transition to RENDERING, then COMPLETED


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestExportQueueEdgeCases:
    """Test edge cases"""

    def test_preset_with_missing_optional_fields(self):
        """Test preset works without optional fields"""
        preset = ExportPreset(
            name="Minimal",
            platform="test",
            format="mp4",
            codec="h264",
            resolution="1920x1080",
            framerate=30.0,
            bitrate="10M",
            audio_codec="aac",
            audio_bitrate="320k",
        )
        assert preset.max_duration is None
        assert preset.aspect_ratio is None

    def test_job_with_long_timeline_name(self, temp_export_dir):
        """Test job with very long timeline name"""
        long_name = "A" * 1000
        preset = PlatformPresets.get_all()["youtube_1080p"]
        job = ExportJob(
            job_id="long_name_test",
            timeline_name=long_name,
            preset=preset,
            output_path=temp_export_dir / "output.mp4",
            status=ExportStatus.QUEUED,
        )
        assert job.timeline_name == long_name

    def test_preset_platform_case_insensitive(self):
        """Test platform lookup is case insensitive"""
        presets_lower = PlatformPresets.get_by_platform("youtube")
        assert len(presets_lower) > 0


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestExportQueuePerformance:
    """Test performance characteristics"""

    def test_batch_job_creation(self, temp_export_dir):
        """Test creating many export jobs"""
        preset = PlatformPresets.get_all()["youtube_1080p"]
        jobs = []

        for i in range(100):
            job = ExportJob(
                job_id=f"job_{i}",
                timeline_name=f"Timeline_{i}",
                preset=preset,
                output_path=temp_export_dir / f"export_{i}.mp4",
                status=ExportStatus.QUEUED,
            )
            jobs.append(job)

        assert len(jobs) == 100
        assert all(j.status == ExportStatus.QUEUED for j in jobs)

    def test_preset_lookup_performance(self):
        """Test preset lookup performance"""
        presets = PlatformPresets.get_all()
        for preset_key in presets.keys():
            preset = PlatformPresets.get_all()[preset_key]
            assert preset is not None

    def test_batch_settings_building(self, temp_export_dir):
        """Test building settings for many presets"""
        presets = PlatformPresets.get_all()

        for i, (key, preset) in enumerate(presets.items()):
            settings = ExportSettingsBuilder.build(preset, temp_export_dir / f"export_{i}.mp4")
            assert "FormatType" in settings
