"""High-signal unit tests for src/core/quality_analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from src.core.quality_analyzer import (
    AudioAnalyzer,
    AudioMetrics,
    ClippingValidator,
    ComplianceChecker,
    FFProbeCommand,
    FramerateParser,
    QualityAnalyzer,
    QualityIssue,
    QualityReport,
    QualityScoreCalculator,
    QualityStandards,
    RecommendationEngine,
    Severity,
    VideoAnalyzer,
    VideoMetrics,
    VideoMetricsBuilder,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Utility helpers for fixtures/mocks
# ---------------------------------------------------------------------------


def _build_ffprobe_video_payload(
    *,
    width: int = 1920,
    height: int = 1080,
    fps: str = "30/1",
    codec: str = "h264",
    duration: float = 60.0,
) -> Dict[str, Any]:
    return {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": codec,
                "width": width,
                "height": height,
                "r_frame_rate": fps,
                "bit_rate": "8000000",
                "pix_fmt": "yuv420p",
                "color_space": "rec709",
            }
        ],
        "format": {"duration": duration},
    }


def _build_ffprobe_audio_payload(
    *,
    sample_rate: int = 48000,
    channels: int = 2,
    codec: str = "aac",
    bit_rate: str = "256000",
) -> Dict[str, Any]:
    return {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": codec,
                "sample_rate": str(sample_rate),
                "channels": channels,
                "bit_rate": bit_rate,
            }
        ]
    }


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


class TestFramerateParser:
    def test_parse_fraction(self):
        assert FramerateParser.parse("30000/1001") == pytest.approx(29.97003, rel=1e-6)

    def test_parse_simple_float(self):
        assert FramerateParser.parse("60") == 60.0

    def test_parse_invalid_returns_default(self, caplog):
        caplog.set_level("WARNING")
        assert FramerateParser.parse("bad_value") == 30.0
        assert "Invalid framerate" in caplog.text


class TestVideoMetricsBuilder:
    def test_build_from_stream(self):
        metrics = VideoMetricsBuilder.build(
            _build_ffprobe_video_payload()["streams"][0],
            {"duration": 12.34},
        )
        assert metrics.resolution == "1920x1080"
        assert metrics.framerate == 30.0
        assert metrics.duration == pytest.approx(12.34)
        assert metrics.codec == "h264"


class TestRecommendationEngine:
    def test_no_issues_returns_success_message(self):
        recs = RecommendationEngine.generate([])
        assert recs == ["✅ No issues detected - video meets quality standards"]

    def test_issues_generate_category_suggestions(self):
        issues = [
            QualityIssue(category="video", severity=Severity.WARNING, message="Low resolution"),
            QualityIssue(category="audio", severity=Severity.INFO, message="Slight hiss"),
        ]
        recs = RecommendationEngine.generate(issues)
        assert "Video:" in recs[0]
        assert "Audio:" in recs[1]


class TestQualityScoreCalculator:
    def test_score_without_issues_is_100(self):
        assert QualityScoreCalculator.calculate([]) == 100.0

    def test_score_with_mixed_issues_applies_penalties(self):
        issues = [
            QualityIssue(category="a", severity=Severity.CRITICAL, message="x"),
            QualityIssue(category="b", severity=Severity.WARNING, message="y"),
            QualityIssue(category="c", severity=Severity.INFO, message="z"),
        ]
        assert QualityScoreCalculator.calculate(issues) == pytest.approx(74.0)


# ---------------------------------------------------------------------------
# Video analyzer tests
# ---------------------------------------------------------------------------


class TestVideoAnalyzer:
    def test_analyze_successful(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        analyzer = VideoAnalyzer()
        video_path = tmp_path / "sample.mp4"
        video_path.write_text("placeholder")

        payload = _build_ffprobe_video_payload()
        monkeypatch.setattr(FFProbeCommand, "execute_video_analysis", lambda _path: payload)

        issues: List[QualityIssue] = []
        metrics = analyzer.analyze(video_path, issues)

        assert metrics and metrics.resolution == "1920x1080"
        assert issues == []

    def test_analyze_no_stream_logs_issue(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        analyzer = VideoAnalyzer()
        video_path = tmp_path / "sample.mp4"
        video_path.write_text("placeholder")

        monkeypatch.setattr(FFProbeCommand, "execute_video_analysis", lambda _path: {"streams": []})

        issues: List[QualityIssue] = []
        result = analyzer.analyze(video_path, issues)

        assert result is None
        assert issues and issues[0].severity is Severity.CRITICAL


# ---------------------------------------------------------------------------
# Audio analyzer tests (heavily mocked to avoid native deps)
# ---------------------------------------------------------------------------


class TestAudioAnalyzer:
    def test_analyze_reports_warning_when_command_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        analyzer = AudioAnalyzer()
        video_path = tmp_path / "sample.mp4"
        video_path.write_text("placeholder")

        monkeypatch.setattr(FFProbeCommand, "execute_audio_analysis", lambda _path: None)

        issues: List[QualityIssue] = []
        result = analyzer.analyze(video_path, issues)

        assert result is None
        assert issues and issues[0].severity is Severity.WARNING

    def test_analyze_with_stubbed_metrics(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        analyzer = AudioAnalyzer()
        video_path = tmp_path / "sample.mp4"
        video_path.write_bytes(b"data")

        payload = _build_ffprobe_audio_payload()
        monkeypatch.setattr(FFProbeCommand, "execute_audio_analysis", lambda _path: payload)

        # Stub the heavy AV analysis inside AudioMetricsBuilder
        class DummyMetrics(AudioMetrics):
            pass

        dummy_metrics = DummyMetrics(
            sample_rate=22050,
            channels=2,
            codec="aac",
            bitrate="256000",
            loudness_lufs=-20.0,
            peak_db=-2.0,
            clipping_detected=False,
            silence_percent=4.0,
            dynamic_range=14.0,
        )

        monkeypatch.setattr(
            "src.core.quality_analyzer.AudioMetricsBuilder.build",
            lambda _stream, _path: dummy_metrics,
        )

        issues: List[QualityIssue] = []
        metrics = analyzer.analyze(video_path, issues)

        assert metrics is dummy_metrics
        # validators should have run and potentially appended issues based on dummy data
        assert any(issue.category == "audio" for issue in issues)


# ---------------------------------------------------------------------------
# Compliance checker tests
# ---------------------------------------------------------------------------


class TestComplianceChecker:
    def test_compliance_matrix(self):
        video = VideoMetrics(
            resolution="1920x1080",
            framerate=30.0,
            codec="h264",
            bitrate="8M",
            duration=120.0,
            keyframe_interval=2.0,
            pixel_format="yuv420p",
            color_space="rec709",
            broadcast_safe=True,
        )
        audio = AudioMetrics(
            sample_rate=48000,
            channels=2,
            codec="aac",
            bitrate="256k",
            loudness_lufs=-23.0,
            peak_db=-2.0,
            clipping_detected=False,
            silence_percent=2.0,
            dynamic_range=14.0,
        )

        results = ComplianceChecker.check_all(video, audio)
        assert results["ebu_r128"] is True
        assert results["youtube_recommended"] is True
        assert results["broadcast_safe"] is True


# ---------------------------------------------------------------------------
# End-to-end orchestration tests
# ---------------------------------------------------------------------------


class TestQualityAnalyzerOrchestration:
    def test_analyze_file_happy_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        video_path = tmp_path / "video.mp4"
        video_path.write_text("placeholder")

        monkeypatch.setattr(
            FFProbeCommand,
            "execute_video_analysis",
            lambda _path: _build_ffprobe_video_payload(),
        )
        monkeypatch.setattr(
            FFProbeCommand,
            "execute_audio_analysis",
            lambda _path: _build_ffprobe_audio_payload(),
        )

        monkeypatch.setattr(
            "src.core.quality_analyzer.AudioMetricsBuilder.build",
            lambda *_args, **_kwargs: AudioMetrics(
                sample_rate=48000,
                channels=2,
                codec="aac",
                bitrate="256k",
                loudness_lufs=-23.0,
                peak_db=-2.0,
                clipping_detected=False,
                silence_percent=1.0,
                dynamic_range=12.0,
            ),
        )

        analyzer = QualityAnalyzer()
        report = analyzer.analyze_file(video_path)

        assert isinstance(report, QualityReport)
        assert report.overall_score <= 100.0
        assert report.video_metrics is not None
        assert report.audio_metrics is not None
        assert isinstance(report.recommendations, list)

    def test_export_report_writes_json(self, tmp_path: Path):
        report = QualityReport(
            overall_score=95.0,
            issues=[QualityIssue(category="audio", severity=Severity.INFO, message="Minor hiss")],
            compliance_status={"ebu_r128": True},
            recommendations=["Everything looks good"],
        )

        output = tmp_path / "report.json"
        assert QualityAnalyzer.export_report(report, output) is True

        payload = json.loads(output.read_text())
        assert payload["overall_score"] == 95.0
        assert payload["issues"][0]["category"] == "audio"

    def test_analyze_timeline_without_resolve_returns_error(self):
        analyzer = QualityAnalyzer(resolve_api=None)
        report = analyzer.analyze_timeline()
        assert report.overall_score == 0.0
        assert report.issues[0].severity is Severity.CRITICAL
