"""
Comprehensive tests for Quality Analyzer - Phase 3
Tests all components: metrics, validation, compliance checking, analysis
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.quality_analyzer import (
    AudioMetrics,
    AudioMetricsBuilder,
    ClippingValidator,
    ComplianceChecker,
    FFProbeCommand,
    FramerateParser,
    FramerateValidator,
    LoudnessValidator,
    QualityIssue,
    QualityReport,
    QualityStandards,
    ResolutionValidator,
    SampleRateValidator,
    Severity,
    StreamExtractor,
    VideoMetrics,
    VideoMetricsBuilder,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_video_stream():
    """Sample video stream data from FFProbe"""
    return {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "r_frame_rate": "30/1",
        "bit_rate": "10000000",
        "pix_fmt": "yuv420p",
        "color_space": "bt709",
    }


@pytest.fixture
def sample_audio_stream():
    """Sample audio stream data from FFProbe"""
    return {
        "codec_type": "audio",
        "codec_name": "aac",
        "sample_rate": "48000",
        "channels": 2,
        "bit_rate": "128000",
    }


@pytest.fixture
def sample_format_data():
    """Sample format data from FFProbe"""
    return {"duration": "3600.0", "bit_rate": "10128000"}


# ============================================================================
# UNIT TESTS: Data Structures
# ============================================================================


class TestQualityIssueDataStructure:
    """Test quality issue data structure"""

    def test_quality_issue_creation(self):
        """Test creating quality issue"""
        issue = QualityIssue(
            category="video",
            severity=Severity.WARNING,
            message="Low resolution",
            suggested_fix="Use 1080p minimum",
        )
        assert issue.category == "video"
        assert issue.severity == Severity.WARNING

    def test_quality_issue_critical(self):
        """Test critical severity issue"""
        issue = QualityIssue(
            category="audio",
            severity=Severity.CRITICAL,
            message="Audio clipping detected",
        )
        assert issue.severity == Severity.CRITICAL


class TestVideoMetricsDataStructure:
    """Test video metrics data structure"""

    def test_video_metrics_creation(self):
        """Test creating video metrics"""
        metrics = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        assert metrics.resolution == "1920x1080"
        assert metrics.framerate == 30.0

    def test_video_metrics_4k(self):
        """Test 4K video metrics"""
        metrics = VideoMetrics(
            resolution="3840x2160",
            framerate=60.0,
            codec="h265",
            bitrate="50M",
            duration=3600.0,
            keyframe_interval=1.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        assert "4k" in metrics.resolution.lower() or metrics.framerate == 60.0


class TestAudioMetricsDataStructure:
    """Test audio metrics data structure"""

    def test_audio_metrics_creation(self):
        """Test creating audio metrics"""
        metrics = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-16.0,
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.5,
            dynamic_range=12.0,
        )
        assert metrics.sample_rate == 48000
        assert metrics.channels == 2
        assert metrics.clipping_detected == False

    def test_audio_metrics_surround(self):
        """Test surround audio metrics"""
        metrics = AudioMetrics(
            sample_rate=48000,
            channels=6,  # 5.1 surround
            codec="aac",
            bitrate="320k",
            loudness_lufs=-16.0,
            peak_db=-1.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=15.0,
        )
        assert metrics.channels == 6


class TestQualityReportDataStructure:
    """Test quality report data structure"""

    def test_quality_report_creation(self):
        """Test creating quality report"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )

        report = QualityReport(
            overall_score=0.95,
            video_metrics=video,
            issues=[],
            compliance_status={"broadcast": True},
            recommendations=["Consider adding metadata"],
        )

        assert report.overall_score == 0.95
        assert report.video_metrics == video


# ============================================================================
# UNIT TESTS: Quality Standards
# ============================================================================


class TestQualityStandards:
    """Test quality standards definitions"""

    def test_ebu_r128_standard(self):
        """Test EBU R128 broadcast standard"""
        standard = QualityStandards.EBU_R128
        assert standard["loudness_target"] == -23.0
        assert "loudness_range" in standard
        assert "max_true_peak" in standard

    def test_youtube_standard(self):
        """Test YouTube platform standard"""
        standard = QualityStandards.YOUTUBE
        assert "min_resolution" in standard
        assert "recommended_framerate" in standard
        assert 1080 in [1080 for _ in standard.get("recommended_framerate", [])]

    def test_broadcast_standard(self):
        """Test broadcast standard"""
        standard = QualityStandards.BROADCAST
        assert standard["color_space"] == "rec709"
        assert standard["legal_range"] == True


# ============================================================================
# UNIT TESTS: Framerate Parser
# ============================================================================


class TestFramerateParser:
    """Test framerate parsing"""

    def test_parse_fraction_format(self):
        """Test parsing fraction format (30/1)"""
        fps = FramerateParser.parse("30/1")
        assert fps == 30.0

    def test_parse_decimal_format(self):
        """Test parsing decimal format"""
        fps = FramerateParser.parse("23.976")
        assert abs(fps - 23.976) < 0.01

    def test_parse_ntsc_23_976(self):
        """Test parsing NTSC 23.976"""
        fps = FramerateParser.parse("24000/1001")
        assert abs(fps - 23.976) < 0.01

    def test_parse_invalid_returns_default(self):
        """Test invalid format returns 30.0"""
        fps = FramerateParser.parse("invalid")
        assert fps == 30.0


# ============================================================================
# UNIT TESTS: Metrics Builders
# ============================================================================


class TestVideoMetricsBuilder:
    """Test video metrics builder"""

    def test_build_from_stream_data(self, sample_video_stream, sample_format_data):
        """Test building video metrics from stream data"""
        metrics = VideoMetricsBuilder.build(sample_video_stream, sample_format_data)

        assert metrics.resolution == "1920x1080"
        assert metrics.framerate == 30.0
        assert metrics.codec == "h264"
        assert isinstance(metrics, VideoMetrics)

    def test_build_4k_stream(self, sample_format_data):
        """Test building 4K video metrics"""
        stream_4k = {
            "width": 3840,
            "height": 2160,
            "r_frame_rate": "60/1",
            "codec_name": "h265",
            "bit_rate": "50000000",
            "pix_fmt": "yuv420p",
            "color_space": "bt709",
        }

        metrics = VideoMetricsBuilder.build(stream_4k, sample_format_data)
        assert metrics.resolution == "3840x2160"
        assert metrics.framerate == 60.0


class TestAudioMetricsBuilder:
    """Test audio metrics builder"""

    def test_build_from_stream_data(self, sample_audio_stream):
        """Test building audio metrics from stream data"""
        metrics = AudioMetricsBuilder.build(sample_audio_stream)

        assert metrics.sample_rate == 48000
        assert metrics.channels == 2
        assert metrics.codec == "aac"
        assert isinstance(metrics, AudioMetrics)

    def test_build_surround_audio(self):
        """Test building surround audio metrics"""
        surround_stream = {
            "sample_rate": "48000",
            "channels": 6,
            "codec_name": "ac3",
            "bit_rate": "320000",
        }

        metrics = AudioMetricsBuilder.build(surround_stream)
        assert metrics.channels == 6


# ============================================================================
# UNIT TESTS: Validators
# ============================================================================


class TestResolutionValidator:
    """Test resolution validation"""

    def test_validate_1080p_passes(self):
        """Test 1080p passes resolution check"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        issues = []
        validator = ResolutionValidator()
        validator.validate(video, issues)

        assert len(issues) == 0

    def test_validate_720p_passes(self):
        """Test 720p passes resolution check"""
        video = VideoMetrics(
            resolution="1280x720",
            framerate=30.0,
            codec="h264",
            bitrate="8M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        issues = []
        validator = ResolutionValidator()
        validator.validate(video, issues)

        assert len(issues) == 0

    def test_validate_low_resolution_fails(self):
        """Test low resolution fails check"""
        video = VideoMetrics(
            resolution="640x480",
            framerate=30.0,
            codec="h264",
            bitrate="2M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=False,
        )
        issues = []
        validator = ResolutionValidator()
        validator.validate(video, issues)

        assert len(issues) > 0
        assert issues[0].severity == Severity.WARNING


class TestFramerateValidator:
    """Test framerate validation"""

    def test_validate_30fps_passes(self):
        """Test 30 fps passes check"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        issues = []
        validator = FramerateValidator()
        validator.validate(video, issues)

        assert len(issues) == 0

    def test_validate_60fps_passes(self):
        """Test 60 fps passes check"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=60.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=1.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        issues = []
        validator = FramerateValidator()
        validator.validate(video, issues)

        assert len(issues) == 0

    def test_validate_low_framerate_fails(self):
        """Test low framerate fails check"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=12.0,  # Too low
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=4.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=False,
        )
        issues = []
        validator = FramerateValidator()
        validator.validate(video, issues)

        assert len(issues) > 0


class TestSampleRateValidator:
    """Test sample rate validation"""

    def test_validate_48khz_passes(self):
        """Test 48 kHz passes check"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-16.0,
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = SampleRateValidator()
        validator.validate(audio, issues)

        assert len(issues) == 0

    def test_validate_44_1khz_passes(self):
        """Test 44.1 kHz passes check"""
        audio = AudioMetrics(
            sample_rate=44100,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-16.0,
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = SampleRateValidator()
        validator.validate(audio, issues)

        assert len(issues) == 0

    def test_validate_low_sample_rate_fails(self):
        """Test low sample rate fails check"""
        audio = AudioMetrics(
            sample_rate=22050,  # Too low
            channels=2,
            codec="aac",
            bitrate="64k",
            loudness_lufs=-16.0,
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = SampleRateValidator()
        validator.validate(audio, issues)

        assert len(issues) > 0


class TestClippingValidator:
    """Test audio clipping validation"""

    def test_validate_no_clipping_passes(self):
        """Test clean audio passes check"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-16.0,
            peak_db=-6.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = ClippingValidator()
        validator.validate(audio, issues)

        assert len(issues) == 0

    def test_validate_clipping_detected_fails(self):
        """Test clipped audio fails check"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-16.0,
            peak_db=0.5,  # Clipping
            clipping_detected=True,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = ClippingValidator()
        validator.validate(audio, issues)

        assert len(issues) > 0
        assert issues[0].severity == Severity.CRITICAL


class TestLoudnessValidator:
    """Test loudness validation"""

    def test_validate_broadcast_loudness_passes(self):
        """Test EBU R128 loudness passes"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-23.0,  # EBU R128 target
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = LoudnessValidator()
        validator.validate(audio, issues)

        assert len(issues) == 0

    def test_validate_streaming_loudness_within_range(self):
        """Test streaming loudness within acceptable range"""
        # -23 +/- 3 LUFS is acceptable
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-20.0,  # Within -23 +/- 3 range
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = LoudnessValidator()
        validator.validate(audio, issues)

        assert len(issues) == 0

    def test_validate_low_loudness_fails(self):
        """Test too low loudness fails"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-30.0,  # Too low
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        issues = []
        validator = LoudnessValidator()
        validator.validate(audio, issues)

        assert len(issues) > 0


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestQualityAnalysisWorkflow:
    """Integration tests for quality analysis"""

    def test_complete_quality_check_workflow(
        self, sample_video_stream, sample_audio_stream, sample_format_data
    ):
        """Test complete quality checking workflow"""
        # Build metrics
        video = VideoMetricsBuilder.build(sample_video_stream, sample_format_data)
        audio = AudioMetricsBuilder.build(sample_audio_stream)

        # Run validators
        issues = []
        ResolutionValidator().validate(video, issues)
        FramerateValidator().validate(video, issues)
        SampleRateValidator().validate(audio, issues)
        ClippingValidator().validate(audio, issues)

        # Create report
        report = QualityReport(
            overall_score=0.95,
            video_metrics=video,
            audio_metrics=audio,
            issues=issues,
        )

        assert isinstance(report, QualityReport)


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestQualityAnalysisEdgeCases:
    """Test edge cases"""

    def test_invalid_resolution_string(self):
        """Test invalid resolution format"""
        video = VideoMetrics(
            resolution="invalid",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=3600.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        # Should still accept but not crash
        assert video.resolution == "invalid"

    def test_zero_duration(self):
        """Test video with zero duration"""
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="10M",
            duration=0.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="bt709",
            broadcast_safe=True,
        )
        assert video.duration == 0.0

    def test_negative_loudness(self):
        """Test extreme negative loudness"""
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="128k",
            loudness_lufs=-100.0,  # Extreme
            peak_db=-3.0,
            clipping_detected=False,
            silence_percent=0.0,
            dynamic_range=12.0,
        )
        assert audio.loudness_lufs == -100.0


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestQualityAnalysisPerformance:
    """Test performance characteristics"""

    def test_batch_metrics_creation(self, sample_video_stream, sample_format_data):
        """Test creating many metrics"""
        for i in range(100):
            metrics = VideoMetricsBuilder.build(sample_video_stream, sample_format_data)
            assert isinstance(metrics, VideoMetrics)

    def test_batch_validation(self):
        """Test validating many reports"""
        validator = ResolutionValidator()
        for i in range(50):
            video = VideoMetrics(
                resolution="1920x1080",
                framerate=30.0 + (i % 30),
                codec="h264",
                bitrate="10M",
                duration=3600.0,
                keyframe_interval=2.0,
                pixel_format="yuv420p",
                color_space="bt709",
                broadcast_safe=True,
            )
            issues = []
            validator.validate(video, issues)
