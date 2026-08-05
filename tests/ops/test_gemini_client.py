"""
Tests for GeminiClient — dual-provider AI client with video intelligence.

Tests provider detection, caching, transcript normalization, fallback logic,
and the full analysis pipeline using mocked responses.
"""

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ops.gemini_client import (
    AIProvider,
    GeminiClient,
    GEMINI_PREFERRED_LANGUAGES,
)


# ─── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def mock_config():
    """Create a minimal configparser for testing."""
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read_dict({
        "gemini": {
            "enabled": "true",
            "api_key_env": "TEST_GEMINI_KEY",
            "model": "gemini-2.5-pro",
            "cache_dir": tempfile.mkdtemp(),
            "daily_usd_cap": "10.00",
            "max_calls_per_video": "3",
            "request_timeout_s": "30",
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
    """GeminiClient with no API keys set."""
    with patch.dict(os.environ, {}, clear=True):
        # Ensure test keys are not set
        os.environ.pop("TEST_GEMINI_KEY", None)
        os.environ.pop("TEST_OPENROUTER_KEY", None)
        return GeminiClient(mock_config)


@pytest.fixture
def client_gemini_only(mock_config):
    """GeminiClient with only Google AI key."""
    with patch.dict(os.environ, {"TEST_GEMINI_KEY": "fake-gemini-key"}, clear=True):
        return GeminiClient(mock_config)


@pytest.fixture
def client_openrouter_only(mock_config):
    """GeminiClient with only OpenRouter key."""
    with patch.dict(
        os.environ,
        {"TEST_OPENROUTER_KEY": "fake-or-key"},
        clear=True,
    ):
        return GeminiClient(mock_config)


MOCK_FULL_RESPONSE = {
    "transcript": {
        "language": "ku",
        "language_name": "Kurdish (Sorani)",
        "segments": [
            {"t0": 0.0, "t1": 3.2, "text": "سڵاو، چۆنیت؟", "speaker": "Speaker 1", "confidence": 0.95},
            {"t0": 3.5, "t1": 6.1, "text": "باشم، سوپاس", "speaker": "Speaker 2", "confidence": 0.92},
        ],
    },
    "scenes": [
        {
            "start": 0.0, "end": 10.0,
            "description": "Two people having a conversation in a cafe",
            "location": "indoor cafe", "time_of_day": "afternoon",
            "shot_type": "medium", "dominant_colors": ["warm brown", "cream"],
            "mood": "friendly, casual",
        },
    ],
    "key_moments": [
        {"time": 3.5, "type": "emotional_peak", "description": "Speaker smiles warmly", "importance": 0.85},
    ],
    "chapters": [
        {"start": 0.0, "end": 30.0, "title": "Greeting", "summary": "Two friends greet each other"},
    ],
    "cut_suggestions": [
        {"start": 7.0, "end": 9.0, "reason": "dead_air", "description": "2 seconds of silence", "confidence": 0.7},
    ],
    "color_mood": {
        "overall_palette": ["warm", "earth tones"],
        "overall_mood": "casual, warm",
        "lut_recommendation": "Warm Tone LUT",
        "per_scene_notes": [],
    },
    "broll_suggestions": [
        {"insert_at": 5.0, "duration": 3.0, "search_query": "coffee cups on table", "reason": "Contextual visual"},
    ],
    "audio_quality": {
        "overall_rating": "good",
        "background_noise": "low",
        "echo": False, "wind": False,
        "mic_proximity": "close",
        "recommendations": ["Normalize to -14 LUFS"],
    },
    "speakers": [
        {"id": "Speaker 1", "speaking_time_pct": 55, "description": "Male, Kurdish accent"},
        {"id": "Speaker 2", "speaking_time_pct": 45, "description": "Female, Kurdish accent"},
    ],
    "technical_qc": {
        "resolution_adequate": True,
        "needs_stabilization": False,
        "has_interlacing": False,
        "framerate_notes": "30fps",
        "codec_notes": "H.264",
    },
    "editorial_notes": "Good conversation flow. Consider tightening the pause at 7-9s.",
}


# ─── Provider Detection ─────────────────────────────────────────────────


class TestProviderDetection:
    def test_no_keys_falls_back_to_local(self, client_no_keys):
        assert client_no_keys.primary_provider == AIProvider.LOCAL_WHISPER

    def test_gemini_key_selects_google_direct(self, client_gemini_only):
        assert client_gemini_only.primary_provider == AIProvider.GOOGLE_DIRECT

    def test_openrouter_key_selects_openrouter(self, client_openrouter_only):
        assert client_openrouter_only.primary_provider == AIProvider.OPENROUTER


# ─── Language Detection ──────────────────────────────────────────────────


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


# ─── Caching ─────────────────────────────────────────────────────────────


class TestCaching:
    def test_cache_write_and_read(self, client_gemini_only):
        key = "test_cache_key_001"
        data = {"test": "value", "number": 42}

        client_gemini_only._write_cache(key, data)
        result = client_gemini_only._read_cache(key)

        assert result == data

    def test_cache_miss_returns_none(self, client_gemini_only):
        result = client_gemini_only._read_cache("nonexistent_key_xyz")
        assert result is None

    def test_cache_key_deterministic(self, client_gemini_only):
        # Same inputs → same cache key
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video data")
            path = f.name

        try:
            key1 = client_gemini_only._cache_key(path, "test")
            key2 = client_gemini_only._cache_key(path, "test")
            assert key1 == key2

            # Different prompt tag → different key
            key3 = client_gemini_only._cache_key(path, "different")
            assert key1 != key3
        finally:
            os.unlink(path)


# ─── Cost Tracking ───────────────────────────────────────────────────────


class TestCostTracking:
    def test_track_cost_updates_spend(self, client_gemini_only):
        initial = client_gemini_only.daily_spend
        client_gemini_only._track_cost(input_tokens=1000, output_tokens=500, video_seconds=60)
        assert client_gemini_only.daily_spend > initial

    def test_budget_check(self, client_gemini_only):
        assert client_gemini_only._within_budget()

        # Exhaust budget
        client_gemini_only.daily_spend = 999.0
        assert not client_gemini_only._within_budget()

    def test_budget_call_limit(self, client_gemini_only):
        assert client_gemini_only._within_budget()

        # Exhaust call limit
        client_gemini_only.call_count = 999
        assert not client_gemini_only._within_budget()


# ─── Transcript Normalization ────────────────────────────────────────────


class TestTranscriptNormalization:
    def test_normalize_nested_transcript(self):
        raw = {
            "transcript": {
                "language": "ku",
                "segments": [
                    {"t0": 0.0, "t1": 2.5, "text": "سڵاو", "speaker": "Speaker 1", "confidence": 0.95},
                ],
            }
        }
        result = GeminiClient._normalize_transcript(raw)
        assert result["language"] == "ku"
        assert len(result["segments"]) == 1
        assert result["segments"][0]["t0"] == 0.0
        assert result["segments"][0]["speaker"] == "Speaker 1"
        assert result["meta"]["provider"] == "gemini"

    def test_normalize_flat_transcript(self):
        raw = {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 3.0, "text": "Hello", "confidence": 0.9},
            ],
        }
        result = GeminiClient._normalize_transcript(raw)
        assert result["language"] == "en"
        assert result["segments"][0]["t0"] == 0.0
        assert result["segments"][0]["t1"] == 3.0


# ─── Sanity Check ────────────────────────────────────────────────────────


class TestSanityCheck:
    def test_sanity_check_returns_status(self, client_gemini_only):
        check = client_gemini_only.sanity_check()
        assert "provider" in check
        assert "model" in check
        assert check["gemini_key_set"] is True
        assert check["daily_cap"] == 10.00

    def test_sanity_check_no_keys(self, client_no_keys):
        check = client_no_keys.sanity_check()
        assert check["provider"] == "local_whisper"
        assert check["gemini_key_set"] is False


# ─── Full Analysis with Mock ─────────────────────────────────────────────


class TestAnalyzeVideo:
    def test_analyze_returns_cached(self, client_gemini_only):
        """If cached, should return without calling API."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            path = f.name

        try:
            # Pre-populate cache
            key = client_gemini_only._cache_key(path, "full_analysis")
            client_gemini_only._write_cache(key, MOCK_FULL_RESPONSE)

            result = client_gemini_only.analyze_video(path)
            assert result["transcript"]["language"] == "ku"
            assert len(result["scenes"]) == 1
            assert len(result["chapters"]) == 1
        finally:
            os.unlink(path)

    def test_analyze_budget_exceeded(self, client_gemini_only):
        client_gemini_only.daily_spend = 999.0
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            path = f.name

        try:
            result = client_gemini_only.analyze_video(path)
            assert result.get("_skipped") is True
            assert result.get("_error") == "budget_exceeded"
        finally:
            os.unlink(path)

    def test_sub_methods_use_cached_analysis(self, client_gemini_only):
        """describe_scenes, detect_key_moments etc should use cached full analysis."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            path = f.name

        try:
            # Pre-populate cache
            key = client_gemini_only._cache_key(path, "full_analysis")
            client_gemini_only._write_cache(key, MOCK_FULL_RESPONSE)

            scenes = client_gemini_only.describe_scenes(path)
            assert len(scenes) == 1
            assert scenes[0]["description"] == "Two people having a conversation in a cafe"

            moments = client_gemini_only.detect_key_moments(path)
            assert len(moments) == 1
            assert moments[0]["type"] == "emotional_peak"

            chapters = client_gemini_only.generate_chapters(path)
            assert len(chapters) == 1
            assert chapters[0]["title"] == "Greeting"

            broll = client_gemini_only.suggest_broll(path)
            assert len(broll) == 1
            assert "coffee" in broll[0]["search_query"]

            audio = client_gemini_only.assess_audio_quality(path)
            assert audio["overall_rating"] == "good"

            editorial = client_gemini_only.get_editorial_notes(path)
            assert "pause" in editorial.lower()
        finally:
            os.unlink(path)


# ─── Video Intelligence Report ───────────────────────────────────────────


class TestVideoIntelligenceReport:
    def test_from_gemini_response(self):
        from src.ai.video_intelligence import VideoIntelligenceReport

        enriched = dict(MOCK_FULL_RESPONSE)
        enriched["_provider"] = "google_direct"
        enriched["_model"] = "gemini-2.5-pro"
        enriched["_analyzed_at"] = "2026-08-05T10:00:00Z"

        report = VideoIntelligenceReport.from_gemini_response(enriched, video_path="/test/video.mp4")

        assert report.video_path == "/test/video.mp4"
        assert report.provider == "google_direct"
        assert report.transcript_language == "ku"
        assert len(report.transcript_segments) == 2
        assert report.transcript_segments[0].text == "سڵاو، چۆنیت؟"
        assert report.transcript_segments[0].speaker == "Speaker 1"
        assert len(report.scenes) == 1
        assert report.scenes[0].mood == "friendly, casual"
        assert len(report.key_moments) == 1
        assert len(report.chapters) == 1
        assert len(report.cut_suggestions) == 1
        assert len(report.broll_suggestions) == 1
        assert report.audio_quality is not None
        assert report.audio_quality.overall_rating == "good"
        assert len(report.speakers) == 2
        assert report.technical_qc is not None
        assert report.technical_qc.resolution_adequate is True
        assert "pause" in report.editorial_notes.lower()

    def test_to_dict_roundtrip(self):
        from src.ai.video_intelligence import VideoIntelligenceReport

        enriched = dict(MOCK_FULL_RESPONSE)
        enriched["_provider"] = "google_direct"
        enriched["_model"] = "gemini-2.5-pro"
        enriched["_analyzed_at"] = "2026-08-05T10:00:00Z"

        report = VideoIntelligenceReport.from_gemini_response(enriched)
        as_dict = report.to_dict()

        assert isinstance(as_dict, dict)
        assert as_dict["provider"] == "google_direct"
        assert len(as_dict["transcript_segments"]) == 2
        assert len(as_dict["scenes"]) == 1

    def test_empty_response_produces_empty_report(self):
        from src.ai.video_intelligence import VideoIntelligenceReport

        report = VideoIntelligenceReport.from_gemini_response({})
        assert report.transcript_language == ""
        assert len(report.transcript_segments) == 0
        assert len(report.scenes) == 0
        assert report.editorial_notes == ""


# ─── Transcribe Provider Selection ───────────────────────────────────────


class TestTranscribeProviderSelection:
    def test_should_use_gemini_for_kurdish(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("ku") is True
        assert _should_use_gemini("ckb") is True
        assert _should_use_gemini("kmr") is True

    def test_should_use_gemini_for_arabic(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("ar") is True

    def test_should_use_gemini_for_auto(self):
        from src.ops.transcribe import _should_use_gemini

        assert _should_use_gemini("auto") is True
