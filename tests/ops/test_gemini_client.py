"""
Tests for GeminiClient v5 — multi-pass architecture.

Tests FileSession lifecycle, per-pass schema enforcement, multi-pass orchestration,
cost tracking, provider detection, and the VideoIntelligenceReport assembly.
"""

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from src.ai.video_intelligence import (
    AudioQualityReport,
    BrollSuggestion,
    Chapter,
    ColorMoodAnalysis,
    CutSuggestion,
    EditorialSchema,
    KeyMoment,
    PassResult,
    SceneDescription,
    ScenesSchema,
    SpeakerInfo,
    TechnicalQCSchema,
    TranscriptSchema,
    TranscriptSegment,
    VideoIntelligenceReport,
)
from src.ops.gemini_client import (
    AIProvider,
    FileSession,
    GeminiClient,
    GEMINI_PREFERRED_LANGUAGES,
)


# ─── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def mock_config():
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read_dict({
        "gemini": {
            "enabled": "true",
            "api_key_env": "TEST_GEMINI_KEY",
            "model": "gemini-2.5-pro",
            "cache_dir": tempfile.mkdtemp(),
            "daily_usd_cap": "10.00",
            "max_calls_per_video": "20",
            "request_timeout_s": "30",
            "session_ttl_s": "7200",
        },
        "openrouter": {
            "enabled": "true",
            "api_key_env": "TEST_OPENROUTER_KEY",
            "base_url": "https://openrouter.ai/api/v1",
            "vision_model": "google/gemini-2.5-pro-preview",
            "narrative_model": "google/gemini-2.5-pro-preview",
            "reasoning_model": "google/gemini-2.5-pro-preview",
        },
    })
    return cfg


@pytest.fixture
def client_no_keys(mock_config):
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("TEST_GEMINI_KEY", None)
        os.environ.pop("TEST_OPENROUTER_KEY", None)
        return GeminiClient(mock_config)


@pytest.fixture
def client_gemini(mock_config):
    with patch.dict(os.environ, {"TEST_GEMINI_KEY": "fake-gemini-key"}, clear=True):
        return GeminiClient(mock_config)


@pytest.fixture
def client_openrouter(mock_config):
    with patch.dict(os.environ, {"TEST_OPENROUTER_KEY": "fake-or-key"}, clear=True):
        return GeminiClient(mock_config)


# ─── Provider Detection ─────────────────────────────────────────────────


class TestProviderDetection:
    def test_no_keys_falls_back_to_local(self, client_no_keys):
        assert client_no_keys.primary_provider == AIProvider.LOCAL_WHISPER

    def test_gemini_key_selects_google_direct(self, client_gemini):
        assert client_gemini.primary_provider == AIProvider.GOOGLE_DIRECT

    def test_openrouter_key_selects_openrouter(self, client_openrouter):
        assert client_openrouter.primary_provider == AIProvider.OPENROUTER


# ─── Language Preferences ────────────────────────────────────────────────


class TestLanguagePreferences:
    def test_kurdish_sorani_preferred(self):
        assert "ckb" in GEMINI_PREFERRED_LANGUAGES

    def test_kurdish_kurmanji_preferred(self):
        assert "kmr" in GEMINI_PREFERRED_LANGUAGES

    def test_kurdish_generic_preferred(self):
        assert "ku" in GEMINI_PREFERRED_LANGUAGES

    def test_arabic_preferred(self):
        assert "ar" in GEMINI_PREFERRED_LANGUAGES

    def test_auto_preferred(self):
        assert "auto" in GEMINI_PREFERRED_LANGUAGES


# ─── FileSession ─────────────────────────────────────────────────────────


class TestFileSession:
    def test_session_creation(self):
        session = FileSession(
            video_path="/test/video.mp4",
            file_name="files/abc123",
            file_uri="https://generativelanguage.googleapis.com/v1/files/abc123",
            mime_type="video/mp4",
            created_at=time.time(),
            ttl_seconds=7200,
        )
        assert not session.is_expired
        assert session.query_count == 0
        assert session.age_minutes < 1.0

    def test_session_expiry(self):
        session = FileSession(
            video_path="/test/video.mp4",
            file_name="files/abc123",
            file_uri="https://example.com/files/abc123",
            mime_type="video/mp4",
            created_at=time.time() - 8000,  # 2+ hours ago
            ttl_seconds=7200,
        )
        assert session.is_expired

    def test_session_to_dict(self):
        session = FileSession(
            video_path="/test/video.mp4",
            file_name="files/abc123",
            file_uri="https://example.com/files/abc123",
            mime_type="video/mp4",
            created_at=time.time(),
        )
        d = session.to_dict()
        assert d["file_name"] == "files/abc123"
        assert d["is_expired"] is False
        assert "age_minutes" in d

    def test_session_query_count_tracks(self):
        session = FileSession(
            video_path="/test/video.mp4",
            file_name="files/abc123",
            file_uri="https://example.com/files/abc123",
            mime_type="video/mp4",
            created_at=time.time(),
        )
        session.query_count += 1
        session.query_count += 1
        assert session.query_count == 2


# ─── Pydantic Schema Validation ──────────────────────────────────────────


class TestTranscriptSchema:
    def test_valid_transcript(self):
        schema = TranscriptSchema(
            language="ku",
            language_name="Kurdish (Sorani)",
            segments=[
                TranscriptSegment(t0=0.0, t1=3.2, text="سڵاو", speaker="Speaker 1", confidence=0.95),
                TranscriptSegment(t0=3.5, t1=6.1, text="باشم", confidence=0.92),
            ],
        )
        assert schema.language == "ku"
        assert len(schema.segments) == 2
        assert schema.segments[0].speaker == "Speaker 1"
        assert schema.segments[1].speaker is None

    def test_empty_segments_valid(self):
        schema = TranscriptSchema(language="en", segments=[])
        assert len(schema.segments) == 0

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            TranscriptSegment(t0=0, t1=1, text="test", confidence=1.5)

        with pytest.raises(ValidationError):
            TranscriptSegment(t0=0, t1=1, text="test", confidence=-0.1)


class TestScenesSchema:
    def test_valid_scenes(self):
        schema = ScenesSchema(
            scenes=[
                SceneDescription(
                    start=0.0, end=10.0,
                    description="Two people talking in a cafe",
                    shot_type="medium",
                    mood="casual",
                ),
            ],
            key_moments=[
                KeyMoment(time=3.5, type="emotional_peak", description="Smile", importance=0.8),
            ],
            broll_suggestions=[
                BrollSuggestion(insert_at=5.0, search_query="coffee cups", reason="visual context"),
            ],
            color_mood=ColorMoodAnalysis(
                overall_palette=["warm"], overall_mood="friendly",
            ),
        )
        assert len(schema.scenes) == 1
        assert len(schema.key_moments) == 1
        assert schema.color_mood.overall_mood == "friendly"


class TestEditorialSchema:
    def test_valid_editorial(self):
        schema = EditorialSchema(
            chapters=[
                Chapter(start=0, end=30, title="Intro", summary="Speaker introduces topic"),
            ],
            cut_suggestions=[
                CutSuggestion(start=7, end=9, reason="dead_air", description="Silence"),
            ],
            speakers=[
                SpeakerInfo(id="Speaker 1", speaking_time_pct=60),
            ],
            audio_quality=AudioQualityReport(overall_rating="good"),
            editorial_notes="Good flow overall.",
        )
        assert len(schema.chapters) == 1
        assert schema.audio_quality.overall_rating == "good"


class TestTechnicalQCSchema:
    def test_valid_qc(self):
        schema = TechnicalQCSchema(
            resolution_adequate=True,
            needs_stabilization=False,
            framerate_notes="30fps",
        )
        assert schema.resolution_adequate is True
        assert schema.needs_stabilization is False


# ─── VideoIntelligenceReport Assembly ────────────────────────────────────


class TestVideoIntelligenceReport:
    def test_merge_transcript(self):
        report = VideoIntelligenceReport(video_path="/test.mp4")
        transcript = TranscriptSchema(
            language="ku",
            language_name="Kurdish",
            segments=[
                TranscriptSegment(t0=0, t1=3, text="سڵاو", speaker="S1"),
            ],
        )
        report.merge_transcript(transcript)
        assert report.transcript_language == "ku"
        assert len(report.transcript_segments) == 1

    def test_merge_scenes(self):
        report = VideoIntelligenceReport()
        scenes = ScenesSchema(
            scenes=[SceneDescription(start=0, end=10, description="Test scene")],
            key_moments=[KeyMoment(time=5, type="laugh", description="Laugh")],
        )
        report.merge_scenes(scenes)
        assert len(report.scenes) == 1
        assert len(report.key_moments) == 1

    def test_merge_editorial(self):
        report = VideoIntelligenceReport()
        editorial = EditorialSchema(
            chapters=[Chapter(start=0, end=30, title="Ch1")],
            editorial_notes="Good job",
        )
        report.merge_editorial(editorial)
        assert len(report.chapters) == 1
        assert report.editorial_notes == "Good job"

    def test_merge_technical_qc(self):
        report = VideoIntelligenceReport()
        qc = TechnicalQCSchema(resolution_adequate=True)
        report.merge_technical_qc(qc)
        assert report.technical_qc.resolution_adequate is True

    def test_pass_tracking(self):
        report = VideoIntelligenceReport()
        report.passes = [
            PassResult(pass_name="transcription", status="completed", cost_usd=0.01, input_tokens=1000, output_tokens=500),
            PassResult(pass_name="scenes", status="completed", cost_usd=0.02, input_tokens=2000, output_tokens=800),
            PassResult(pass_name="editorial", status="failed", error="timeout"),
            PassResult(pass_name="technical_qc", status="completed", cost_usd=0.005),
        ]
        assert report.total_cost_usd == pytest.approx(0.035)
        assert report.total_tokens == 4300
        assert report.successful_passes == ["transcription", "scenes", "technical_qc"]
        assert report.failed_passes == ["editorial"]
        assert not report.all_passes_completed

    def test_to_transcript_dict(self):
        report = VideoIntelligenceReport(
            provider="google_direct",
            model="gemini-2.5-pro",
            transcript_language="ku",
        )
        report.transcript_segments = [
            TranscriptSegment(t0=0, t1=3, text="test", speaker="S1"),
        ]
        d = report.to_transcript_dict()
        assert d["language"] == "ku"
        assert len(d["segments"]) == 1
        assert d["meta"]["provider"] == "google_direct"

    def test_empty_report(self):
        report = VideoIntelligenceReport()
        assert report.total_cost_usd == 0.0
        assert report.total_tokens == 0
        assert report.successful_passes == []
        assert report.all_passes_completed is True  # vacuously true


# ─── Cache ───────────────────────────────────────────────────────────────


class TestCaching:
    def test_cache_write_and_read(self, client_gemini):
        key = "test_cache_key_v5"
        data = {"test": "value", "number": 42}
        client_gemini._write_cache(key, data)
        result = client_gemini._read_cache(key)
        assert result == data

    def test_cache_miss(self, client_gemini):
        assert client_gemini._read_cache("nonexistent_xyz") is None

    def test_cache_key_deterministic(self, client_gemini):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            path = f.name
        try:
            k1 = client_gemini._cache_key(path, "transcription")
            k2 = client_gemini._cache_key(path, "transcription")
            k3 = client_gemini._cache_key(path, "scenes")
            assert k1 == k2
            assert k1 != k3  # Different pass → different key
        finally:
            os.unlink(path)


# ─── Cost Tracking ───────────────────────────────────────────────────────


class TestCostTracking:
    def test_budget_check(self, client_gemini):
        assert client_gemini._within_budget()
        client_gemini.daily_spend = 999.0
        assert not client_gemini._within_budget()

    def test_budget_call_limit(self, client_gemini):
        assert client_gemini._within_budget()
        client_gemini.call_count = 999
        assert not client_gemini._within_budget()


# ─── Sanity Check ────────────────────────────────────────────────────────


class TestSanityCheck:
    def test_sanity_check_gemini(self, client_gemini):
        check = client_gemini.sanity_check()
        assert check["provider"] == "google_direct"
        assert check["gemini_key_set"] is True
        assert check["active_sessions"] == 0

    def test_sanity_check_no_keys(self, client_no_keys):
        check = client_no_keys.sanity_check()
        assert check["provider"] == "local_whisper"
        assert check["gemini_key_set"] is False


# ─── Multi-Pass Orchestration (no real API calls) ───────────────────────


class TestMultiPassOrchestration:
    def test_local_whisper_returns_empty_report(self, client_no_keys):
        """When no cloud AI is available, returns empty report (no crash)."""
        report = client_no_keys.analyze_video("/fake/video.mp4")
        assert isinstance(report, VideoIntelligenceReport)
        assert report.provider == "local_whisper"
        assert len(report.passes) == 0

    def test_cached_pass_returns_without_api(self, client_gemini):
        """If a pass result is cached, run_pass returns it without calling API."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            path = f.name

        try:
            # Pre-populate cache for transcription pass — use resolved path
            resolved_path = str(Path(path).resolve())
            cache_key = client_gemini._cache_key(resolved_path, "transcription")
            cached_data = {
                "language": "ku",
                "language_name": "Kurdish",
                "segments": [
                    {"t0": 0.0, "t1": 3.0, "text": "سڵاو", "speaker": "S1", "confidence": 0.95}
                ],
            }
            client_gemini._write_cache(cache_key, cached_data)

            # Create a fake session
            session = FileSession(
                video_path=str(Path(path).resolve()),
                file_name="files/test",
                file_uri="https://example.com/files/test",
                mime_type="video/mp4",
                created_at=time.time(),
            )

            result, cost = client_gemini.run_pass(
                session, "transcription", "test prompt", TranscriptSchema,
            )

            assert result is not None
            assert result.language == "ku"
            assert len(result.segments) == 1
            assert cost.get("cached") is True
            assert cost.get("cost_usd") == 0.0
        finally:
            os.unlink(path)


# ─── Transcribe Provider Selection ───────────────────────────────────────


class TestTranscribeProviderSelection:
    def test_should_use_gemini_for_kurdish(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("ku") is True
        assert _should_use_gemini("ckb") is True

    def test_should_use_gemini_for_arabic(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("ar") is True

    def test_should_use_gemini_for_auto(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("auto") is True


# ─── Model Tiering & Parallel Execution ───────────────────────────────────


class TestModelTiering:
    def test_model_pricing_tier_flash(self, client_gemini):
        mock_resp = MagicMock()
        mock_resp.usage_metadata.prompt_token_count = 1_000_000
        mock_resp.usage_metadata.candidates_token_count = 1_000_000

        info = client_gemini._track_cost_from_response(
            mock_resp, "transcription", model_name="gemini-2.5-flash"
        )
        # Flash pricing: $0.075/M in + $0.30/M out = $0.375
        assert info["cost_usd"] == pytest.approx(0.375)

    def test_model_pricing_tier_pro(self, client_gemini):
        mock_resp = MagicMock()
        mock_resp.usage_metadata.prompt_token_count = 1_000_000
        mock_resp.usage_metadata.candidates_token_count = 1_000_000

        info = client_gemini._track_cost_from_response(
            mock_resp, "editorial", model_name="gemini-2.5-pro"
        )
        # Pro pricing: $1.25/M in + $10/M out = $11.25
        assert info["cost_usd"] == pytest.approx(11.25)

