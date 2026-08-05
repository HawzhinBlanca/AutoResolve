"""
Gemini Video Intelligence Client — AutoResolve v4.0

Dual-provider routing: Google AI SDK (direct) → OpenRouter (fallback) → Local Whisper (offline).
Gemini 2.5 Pro is the primary model for all cloud AI tasks. It provides:
  - Multilingual transcription (Kurdish, Arabic, English, etc.)
  - Scene-by-scene visual descriptions
  - Editorial cut suggestions
  - Color/mood analysis per scene
  - Chapter generation
  - B-roll search query suggestions
  - Audio quality assessment
  - Speaker diarization
  - Technical QC (resolution, codec, stabilization)

ADR: This module is the single entry point for all cloud AI. Local models
(faster-whisper, CLIP, V-JEPA) remain for offline/embedding work.
"""

import configparser
import hashlib
import json
import logging
import os
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AIProvider(str, Enum):
    """Cloud AI provider routing."""

    GOOGLE_DIRECT = "google_direct"  # Google AI SDK — default, cheapest, native video
    OPENROUTER = "openrouter"  # OpenRouter API — fallback, switchable models
    LOCAL_WHISPER = "local_whisper"  # faster-whisper — offline, free, no Kurdish


# Languages where Gemini is strongly preferred over Whisper
GEMINI_PREFERRED_LANGUAGES = frozenset({
    "ku", "ckb", "kmr",  # Kurdish (Sorani, Kurmanji)
    "ar",  # Arabic
    "fa",  # Persian/Farsi
    "auto",  # Let Gemini auto-detect
})

# The master prompt sent to Gemini for full video analysis
_VIDEO_ANALYSIS_PROMPT = """You are a professional video editor's AI assistant. Analyze this video thoroughly and return a JSON object with ALL of the following fields. Be precise with timestamps (in seconds, to 1 decimal place).

{
  "transcript": {
    "language": "detected ISO 639-1 code",
    "language_name": "human-readable language name",
    "segments": [
      {"t0": 0.0, "t1": 2.5, "text": "...", "speaker": "Speaker 1", "confidence": 0.95}
    ]
  },
  "scenes": [
    {
      "start": 0.0,
      "end": 15.3,
      "description": "Wide shot of a man walking into a sunlit cafe",
      "location": "indoor cafe",
      "time_of_day": "morning",
      "shot_type": "wide",
      "dominant_colors": ["warm amber", "cream"],
      "mood": "calm, inviting"
    }
  ],
  "key_moments": [
    {
      "time": 23.5,
      "type": "emotional_peak|laugh|dramatic_pause|reaction|key_point|surprise",
      "description": "Speaker makes the audience laugh",
      "importance": 0.9
    }
  ],
  "chapters": [
    {"start": 0.0, "end": 60.0, "title": "Introduction", "summary": "Speaker introduces the topic"}
  ],
  "cut_suggestions": [
    {
      "start": 45.2,
      "end": 52.1,
      "reason": "dead_air|repetition|tangent|filler|mistake",
      "description": "7 seconds of silence and looking at notes",
      "confidence": 0.85
    }
  ],
  "color_mood": {
    "overall_palette": ["warm", "earth tones"],
    "overall_mood": "professional, warm",
    "lut_recommendation": "Film Emulation or Warm Tone LUT",
    "per_scene_notes": [
      {"scene_index": 0, "note": "Slightly underexposed, boost shadows"}
    ]
  },
  "broll_suggestions": [
    {
      "insert_at": 30.0,
      "duration": 5.0,
      "search_query": "city skyline timelapse",
      "reason": "Speaker mentions urban development — visual support needed"
    }
  ],
  "audio_quality": {
    "overall_rating": "good|fair|poor",
    "background_noise": "low|medium|high",
    "echo": false,
    "wind": false,
    "mic_proximity": "close|medium|far",
    "recommendations": ["Apply gentle noise reduction", "Normalize levels to -14 LUFS"]
  },
  "speakers": [
    {"id": "Speaker 1", "speaking_time_pct": 80, "description": "Male, mid-30s, Kurdish accent"}
  ],
  "technical_qc": {
    "resolution_adequate": true,
    "needs_stabilization": false,
    "has_interlacing": false,
    "framerate_notes": "30fps, standard",
    "codec_notes": "H.264, good quality"
  },
  "editorial_notes": "Free-form editorial advice: overall impressions, what works well, what to improve in the edit."
}

Rules:
- Return ONLY valid JSON, no markdown fencing.
- All timestamps in seconds (float).
- If you cannot determine a field, use null or empty array — never omit the key.
- For Kurdish content, transliterate to Latin script in the transcript alongside the original.
"""

_TRANSCRIBE_ONLY_PROMPT = """Transcribe this video's audio with word-level precision. Return JSON:
{
  "language": "ISO 639-1 code",
  "language_name": "human-readable name",
  "segments": [
    {"t0": 0.0, "t1": 2.5, "text": "transcribed text", "speaker": "Speaker 1", "confidence": 0.95}
  ]
}
Rules:
- Return ONLY valid JSON, no markdown fencing.
- All timestamps in seconds (float).
- Identify different speakers with consistent labels.
- For Kurdish (Sorani/Kurmanji), provide both Arabic script and Latin transliteration.
"""


class GeminiClient:
    """
    Dual-provider Gemini client with automatic fallback.

    Priority: Google AI SDK (direct) → OpenRouter → local whisper.
    """

    def __init__(self, config: Optional[configparser.ConfigParser] = None):
        self.config = config or self._load_default_config()
        self._google_client = None
        self._openrouter_client = None
        self._init_lock = threading.Lock()
        self.call_count = 0

        # Gemini direct config
        self.gemini_enabled = (
            self.config.get("gemini", "enabled", fallback="true").lower() == "true"
        )
        self.gemini_model = self.config.get("gemini", "model", fallback="gemini-2.5-pro")
        self.gemini_api_key = os.getenv(
            self.config.get("gemini", "api_key_env", fallback="GOOGLE_AI_API_KEY")
        )
        self.timeout = int(
            self.config.get("gemini", "request_timeout_s", fallback="120")
        )
        self.daily_cap = float(
            self.config.get("gemini", "daily_usd_cap", fallback="10.00")
        )
        self.max_calls = int(
            self.config.get("gemini", "max_calls_per_video", fallback="3")
        )

        # Cache
        self.cache_dir = Path(
            self.config.get("gemini", "cache_dir", fallback="artifacts/cache/gemini")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Cost tracking
        self.daily_spend = self._load_daily_spend()

        # Determine available provider
        self.primary_provider = self._detect_provider()
        logger.info(
            "GeminiClient initialized: provider=%s model=%s",
            self.primary_provider.value,
            self.gemini_model,
        )

    @staticmethod
    def _load_default_config() -> configparser.ConfigParser:
        cfg = configparser.ConfigParser()
        cfg.read(os.getenv("OPS_INI", "conf/ops.ini"))
        return cfg

    def _detect_provider(self) -> AIProvider:
        """Detect which provider is available."""
        if self.gemini_enabled and self.gemini_api_key:
            return AIProvider.GOOGLE_DIRECT
        # Check OpenRouter
        or_key = os.getenv(
            self.config.get("openrouter", "api_key_env", fallback="OPENROUTER_API_KEY")
        )
        if or_key:
            return AIProvider.OPENROUTER
        return AIProvider.LOCAL_WHISPER

    def _get_google_client(self):
        """Lazy-init Google AI client."""
        if self._google_client is None:
            with self._init_lock:
                if self._google_client is None:
                    from google import genai

                    self._google_client = genai.Client(api_key=self.gemini_api_key)
        return self._google_client

    def _get_openrouter_client(self):
        """Lazy-init OpenRouter client (reuses existing module)."""
        if self._openrouter_client is None:
            with self._init_lock:
                if self._openrouter_client is None:
                    from src.ops.openrouter import get_client

                    self._openrouter_client = get_client(self.config)
        return self._openrouter_client

    # ─── Cache ───────────────────────────────────────────────────────────

    def _cache_key(self, video_path: str, prompt_tag: str) -> str:
        """Generate cache key from video path + mtime + prompt tag."""
        p = Path(video_path)
        mtime = p.stat().st_mtime if p.exists() else 0
        raw = f"{video_path}:{mtime}:{prompt_tag}:{self.gemini_model}"
        return hashlib.sha256(raw.encode()).hexdigest()[:20]

    def _read_cache(self, key: str) -> Optional[Dict]:
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: str, data: Dict) -> None:
        cache_file = self.cache_dir / f"{key}.json"
        try:
            cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        except OSError:
            pass

    # ─── Cost Tracking ───────────────────────────────────────────────────

    def _load_daily_spend(self) -> float:
        spend_file = self.cache_dir / f"spend_{time.strftime('%Y%m%d')}.json"
        if spend_file.exists():
            try:
                return json.loads(spend_file.read_text()).get("total", 0.0)
            except (json.JSONDecodeError, OSError):
                pass
        return 0.0

    def _track_cost(self, input_tokens: int = 0, output_tokens: int = 0, video_seconds: float = 0):
        """Track cost estimate. Gemini 2.5 Pro pricing (approx)."""
        # Text: $1.25/M input, $10/M output
        # Video: $0.00065875/sec
        text_cost = (input_tokens / 1_000_000) * 1.25 + (output_tokens / 1_000_000) * 10.0
        video_cost = video_seconds * 0.00065875
        total = text_cost + video_cost
        self.daily_spend += total
        self.call_count += 1

        spend_file = self.cache_dir / f"spend_{time.strftime('%Y%m%d')}.json"
        try:
            spend_file.write_text(json.dumps({
                "total": self.daily_spend,
                "calls": self.call_count,
                "last_call": time.strftime("%H:%M:%S"),
            }))
        except OSError:
            pass

        logger.info(
            "Gemini cost: +$%.4f (daily total: $%.2f / $%.2f cap)",
            total, self.daily_spend, self.daily_cap,
        )

    def _within_budget(self) -> bool:
        return self.daily_spend < self.daily_cap and self.call_count < self.max_calls

    # ─── Google Direct Provider ──────────────────────────────────────────

    def _call_google_direct(
        self,
        video_path: str,
        prompt: str,
        video_seconds: float = 0,
    ) -> Dict[str, Any]:
        """Call Gemini via Google AI SDK with native video upload."""
        from google import genai
        from google.genai import types

        client = self._get_google_client()

        # Upload video file via File API
        logger.info("Uploading video to Gemini File API: %s", video_path)
        video_file = client.files.upload(file=video_path)

        # Poll until processing is complete
        max_wait = self.timeout
        waited = 0
        while video_file.state == "PROCESSING" and waited < max_wait:
            time.sleep(2)
            waited += 2
            video_file = client.files.get(name=video_file.name)

        if video_file.state != "ACTIVE":
            raise RuntimeError(
                f"Gemini file processing failed: state={video_file.state}"
            )

        logger.info("Video uploaded and active: %s", video_file.name)

        # Call Gemini with video + prompt
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_uri(
                            file_uri=video_file.uri,
                            mime_type=video_file.mime_type,
                        ),
                        types.Part.from_text(text=prompt),
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )

        # Parse response
        raw_text = response.text
        result = json.loads(raw_text)

        # Track cost
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        self._track_cost(input_tokens, output_tokens, video_seconds)

        # Cleanup uploaded file
        try:
            client.files.delete(name=video_file.name)
        except Exception:
            pass  # Non-fatal

        return result

    # ─── OpenRouter Fallback Provider ────────────────────────────────────

    def _call_openrouter(
        self,
        video_path: str,
        prompt: str,
        video_seconds: float = 0,
    ) -> Dict[str, Any]:
        """Call Gemini via OpenRouter (sends extracted keyframes as images)."""
        orc = self._get_openrouter_client()

        # Extract keyframes as base64 images
        keyframes = self._extract_keyframes(video_path, max_frames=3)

        result = orc.json_chat(
            model=self.config.get(
                "openrouter", "vision_model", fallback="google/gemini-2.5-pro-preview"
            ),
            system="You are a professional video editor's AI assistant. Analyze the video frames and audio context provided.",
            user=prompt,
            images=keyframes,
        )

        if result.get("_skipped"):
            raise RuntimeError(f"OpenRouter call skipped: {result.get('reason', 'unknown')}")

        self._track_cost(video_seconds=video_seconds)
        return result

    @staticmethod
    def _extract_keyframes(video_path: str, max_frames: int = 3) -> List[str]:
        """Extract evenly-spaced keyframes from video as base64 JPEG strings."""
        import base64

        try:
            import av
            import io
            from PIL import Image

            container = av.open(video_path)
            stream = container.streams.video[0]
            duration = float(container.duration or 0) / 1_000_000.0
            if duration <= 0:
                return []

            # Sample at evenly-spaced positions
            timestamps = [duration * (i + 1) / (max_frames + 1) for i in range(max_frames)]
            frames_b64 = []

            for ts in timestamps:
                try:
                    container.seek(int(ts * 1_000_000))
                    for frame in container.decode(stream):
                        img = frame.to_image()
                        # Resize to 720p max
                        img.thumbnail((1280, 720))
                        buf = io.BytesIO()
                        img.save(buf, format="JPEG", quality=80)
                        frames_b64.append(base64.b64encode(buf.getvalue()).decode())
                        break
                except Exception:
                    continue

            container.close()
            return frames_b64

        except Exception as exc:
            logger.warning("Failed to extract keyframes from %s: %s", video_path, exc)
            return []

    # ─── Public API ──────────────────────────────────────────────────────

    def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """
        Full video intelligence analysis — the master method.

        Returns everything: transcript, scenes, key moments, chapters,
        cut suggestions, color/mood, B-roll suggestions, audio quality,
        speakers, technical QC, and editorial notes.
        """
        cache_key = self._cache_key(video_path, "full_analysis")
        cached = self._read_cache(cache_key)
        if cached:
            logger.info("Returning cached video analysis for %s", video_path)
            return cached

        if not self._within_budget():
            return {"_error": "budget_exceeded", "_skipped": True}

        # Get video duration for cost tracking
        video_seconds = self._get_video_duration(video_path)

        result = self._call_with_fallback(video_path, _VIDEO_ANALYSIS_PROMPT, video_seconds)

        if not result.get("_skipped"):
            # Add provider metadata
            result["_provider"] = self.primary_provider.value
            result["_model"] = self.gemini_model
            result["_analyzed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
            self._write_cache(cache_key, result)

        return result

    def transcribe(
        self,
        video_path: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transcribe video audio using Gemini.

        For Kurdish/Arabic content, this is strongly preferred over faster-whisper.
        Returns segments in the standard AutoResolve schema: {t0, t1, text, confidence}.
        """
        cache_key = self._cache_key(video_path, f"transcribe_{language or 'auto'}")
        cached = self._read_cache(cache_key)
        if cached:
            return cached

        if not self._within_budget():
            return {"_error": "budget_exceeded", "_skipped": True}

        prompt = _TRANSCRIBE_ONLY_PROMPT
        if language and language != "auto":
            prompt += f"\n\nThe primary spoken language is: {language}. Transcribe in that language."

        video_seconds = self._get_video_duration(video_path)
        result = self._call_with_fallback(video_path, prompt, video_seconds)

        if not result.get("_skipped"):
            # Normalize to AutoResolve transcript schema
            result = self._normalize_transcript(result)
            self._write_cache(cache_key, result)

        return result

    def describe_scenes(self, video_path: str) -> List[Dict[str, Any]]:
        """Extract scene-by-scene descriptions."""
        full = self.analyze_video(video_path)
        return full.get("scenes", [])

    def detect_key_moments(self, video_path: str) -> List[Dict[str, Any]]:
        """Extract emotionally significant moments."""
        full = self.analyze_video(video_path)
        return full.get("key_moments", [])

    def suggest_cuts(self, video_path: str) -> List[Dict[str, Any]]:
        """Get AI-suggested cut/trim points."""
        full = self.analyze_video(video_path)
        return full.get("cut_suggestions", [])

    def analyze_color_mood(self, video_path: str) -> Dict[str, Any]:
        """Get color and mood analysis per scene."""
        full = self.analyze_video(video_path)
        return full.get("color_mood", {})

    def generate_chapters(self, video_path: str) -> List[Dict[str, Any]]:
        """Generate YouTube-ready chapter titles and timestamps."""
        full = self.analyze_video(video_path)
        return full.get("chapters", [])

    def suggest_broll(self, video_path: str) -> List[Dict[str, Any]]:
        """Get B-roll insertion recommendations with search queries."""
        full = self.analyze_video(video_path)
        return full.get("broll_suggestions", [])

    def assess_audio_quality(self, video_path: str) -> Dict[str, Any]:
        """Assess audio quality and get cleanup recommendations."""
        full = self.analyze_video(video_path)
        return full.get("audio_quality", {})

    def get_speakers(self, video_path: str) -> List[Dict[str, Any]]:
        """Get speaker diarization data."""
        full = self.analyze_video(video_path)
        return full.get("speakers", [])

    def get_technical_qc(self, video_path: str) -> Dict[str, Any]:
        """Get technical quality control report."""
        full = self.analyze_video(video_path)
        return full.get("technical_qc", {})

    def get_editorial_notes(self, video_path: str) -> str:
        """Get free-form editorial advice from Gemini."""
        full = self.analyze_video(video_path)
        return full.get("editorial_notes", "")

    # ─── Internal Helpers ────────────────────────────────────────────────

    def _call_with_fallback(
        self,
        video_path: str,
        prompt: str,
        video_seconds: float = 0,
    ) -> Dict[str, Any]:
        """Try Google Direct, fall back to OpenRouter, then report failure."""
        providers = []
        if self.primary_provider == AIProvider.GOOGLE_DIRECT:
            providers = [AIProvider.GOOGLE_DIRECT, AIProvider.OPENROUTER]
        elif self.primary_provider == AIProvider.OPENROUTER:
            providers = [AIProvider.OPENROUTER]
        else:
            return {"_error": "no_cloud_provider", "_skipped": True}

        last_error = None
        for provider in providers:
            try:
                if provider == AIProvider.GOOGLE_DIRECT:
                    return self._call_google_direct(video_path, prompt, video_seconds)
                elif provider == AIProvider.OPENROUTER:
                    return self._call_openrouter(video_path, prompt, video_seconds)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Provider %s failed for %s: %s. Trying fallback...",
                    provider.value, video_path, exc,
                )

        return {"_error": str(last_error), "_skipped": True}

    @staticmethod
    def _normalize_transcript(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize Gemini transcript response to AutoResolve schema."""
        # Handle both flat and nested response formats
        if "transcript" in raw and isinstance(raw["transcript"], dict):
            tx = raw["transcript"]
        else:
            tx = raw

        segments = []
        for seg in tx.get("segments", []):
            segments.append({
                "t0": float(seg.get("t0", seg.get("start", 0.0))),
                "t1": float(seg.get("t1", seg.get("end", 0.0))),
                "text": seg.get("text", ""),
                "confidence": float(seg.get("confidence", 0.9)),
                "speaker": seg.get("speaker"),
            })

        return {
            "language": tx.get("language", tx.get("language_name", "unknown")),
            "segments": segments,
            "meta": {
                "provider": "gemini",
                "model": "gemini-2.5-pro",
            },
        }

    @staticmethod
    def _get_video_duration(video_path: str) -> float:
        """Get video duration in seconds."""
        try:
            import av

            with av.open(video_path) as container:
                if container.duration:
                    return container.duration / 1_000_000.0
        except Exception:
            pass
        return 0.0

    def sanity_check(self) -> Dict[str, Any]:
        """Test provider connectivity."""
        return {
            "provider": self.primary_provider.value,
            "model": self.gemini_model,
            "gemini_key_set": bool(self.gemini_api_key),
            "daily_spend": self.daily_spend,
            "daily_cap": self.daily_cap,
            "calls": self.call_count,
        }


# ─── Singleton ───────────────────────────────────────────────────────────

_CLIENT_LOCK = threading.Lock()
_CLIENT: Optional[GeminiClient] = None


def get_gemini_client(config: Optional[configparser.ConfigParser] = None) -> GeminiClient:
    """Return singleton GeminiClient instance."""
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                _CLIENT = GeminiClient(config)
    return _CLIENT
