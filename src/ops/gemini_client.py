"""
Gemini Video Intelligence Client — AutoResolve v5.0

Architecture: Upload-once-query-many with Pydantic schema enforcement.

Provider chain: Google AI SDK (direct) → OpenRouter (fallback) → Local (offline).
Analysis pipeline: 4 isolated passes, each with its own schema, retry, and cache.

Pass 1: Transcription (TranscriptSchema)       — independent
Pass 2: Visual Scenes (ScenesSchema)            — independent  
Pass 3: Editorial Intelligence (EditorialSchema) — depends on Pass 1
Pass 4: Technical QC (TechnicalQCSchema)         — independent

Passes 1 & 2 run in parallel. Pass 3 waits for Pass 1. Pass 4 runs independently.
"""

import asyncio
import configparser
import hashlib
import json
import logging
import os
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class AIProvider(str, Enum):
    """Cloud AI provider routing."""

    GOOGLE_DIRECT = "google_direct"
    OPENROUTER = "openrouter"
    LOCAL_WHISPER = "local_whisper"


# Languages where Gemini is strongly preferred over Whisper
GEMINI_PREFERRED_LANGUAGES = frozenset({
    "ku", "ckb", "kmr",  # Kurdish (Sorani, Kurmanji)
    "ar",                 # Arabic
    "fa",                 # Persian/Farsi
    "auto",               # Let Gemini auto-detect
})


# ─── Analysis Pass Prompts ───────────────────────────────────────────────
# Short, focused prompts. Schema enforcement handles structure.

PASS_PROMPTS = {
    "transcription": (
        "Transcribe this video's audio with speaker diarization. "
        "Identify each speaker consistently. Provide precise timestamps in seconds. "
        "For Kurdish (Sorani/Kurmanji), provide both Arabic script and Latin transliteration."
    ),
    "scenes": (
        "Analyze this video visually. For each distinct scene or shot change, describe: "
        "what's happening, the location, shot type, dominant colors, and emotional mood. "
        "Identify emotionally significant key moments (laughs, dramatic pauses, reactions). "
        "Suggest B-roll insertion points with specific stock footage search queries."
    ),
    "editorial": (
        "You are a professional video editor reviewing this video. Given the transcript below, provide:\n"
        "1. YouTube-ready chapter titles and timestamps\n"
        "2. Sections to cut (dead air, repetition, tangents, filler words, mistakes)\n"
        "3. Speaker analysis (who speaks how much)\n"
        "4. Audio quality assessment (noise, echo, mic proximity)\n"
        "5. Free-form editorial advice for improving the final edit\n\n"
        "TRANSCRIPT:\n{transcript_text}"
    ),
    "technical_qc": (
        "Assess the technical quality of this video footage. Check: "
        "resolution adequacy, stabilization needs, interlacing artifacts, "
        "framerate, codec quality, exposure/dynamic range, and focus/sharpness."
    ),
}


# ─── File Session ────────────────────────────────────────────────────────


class FileSession:
    """
    Manages a single uploaded video file on the Gemini File API.

    Upload once, reuse for all analysis passes. Files persist for 48h on Google's
    servers. We keep a local reference and only delete on explicit close or TTL.
    """

    def __init__(
        self,
        video_path: str,
        file_name: str,
        file_uri: str,
        mime_type: str,
        created_at: float,
        ttl_seconds: float = 7200,  # 2 hours default
    ):
        self.video_path = video_path
        self.file_name = file_name
        self.file_uri = file_uri
        self.mime_type = mime_type
        self.created_at = created_at
        self.ttl_seconds = ttl_seconds
        self.query_count = 0

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl_seconds

    @property
    def age_minutes(self) -> float:
        return (time.time() - self.created_at) / 60.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "file_name": self.file_name,
            "file_uri": self.file_uri,
            "mime_type": self.mime_type,
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "query_count": self.query_count,
            "age_minutes": round(self.age_minutes, 1),
            "is_expired": self.is_expired,
        }


# ─── GeminiClient ────────────────────────────────────────────────────────


class GeminiClient:
    """
    Multi-pass Gemini video intelligence client.

    Upload video once via File API, run focused analysis passes with
    Pydantic schema enforcement, track real costs from usage_metadata.
    """

    def __init__(self, config: Optional[configparser.ConfigParser] = None):
        self.config = config or self._load_default_config()
        self._google_client = None
        self._init_lock = threading.Lock()
        self.call_count = 0

        # Config
        self.gemini_enabled = (
            self.config.get("gemini", "enabled", fallback="true").lower() == "true"
        )
        self.gemini_model = self.config.get("gemini", "model", fallback="gemini-2.5-pro")
        self.flash_model = self.config.get("gemini", "flash_model", fallback="gemini-2.5-flash")
        self.gemini_api_key = os.getenv(
            self.config.get("gemini", "api_key_env", fallback="GOOGLE_AI_API_KEY")
        )
        self.timeout = int(self.config.get("gemini", "request_timeout_s", fallback="120"))
        self.daily_cap = float(self.config.get("gemini", "daily_usd_cap", fallback="10.00"))
        self.max_calls = int(self.config.get("gemini", "max_calls_per_video", fallback="8"))
        self.session_ttl = float(self.config.get("gemini", "session_ttl_s", fallback="7200"))

        # Cache
        self.cache_dir = Path(
            self.config.get("gemini", "cache_dir", fallback="artifacts/cache/gemini")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Cost tracking — real usage_metadata based
        self.daily_spend = self._load_daily_spend()

        # Active file sessions (video_path → FileSession)
        self._sessions: Dict[str, FileSession] = {}
        self._session_lock = threading.Lock()

        # Provider detection
        self.primary_provider = self._detect_provider()
        logger.info(
            "GeminiClient v5 initialized: provider=%s pro_model=%s flash_model=%s",
            self.primary_provider.value,
            self.gemini_model,
            self.flash_model,
        )

    @staticmethod
    def _load_default_config() -> configparser.ConfigParser:
        cfg = configparser.ConfigParser()
        cfg.read(os.getenv("OPS_INI", "conf/ops.ini"))
        return cfg

    def _detect_provider(self) -> AIProvider:
        if self.gemini_enabled and self.gemini_api_key:
            return AIProvider.GOOGLE_DIRECT
        or_key = os.getenv(
            self.config.get("openrouter", "api_key_env", fallback="OPENROUTER_API_KEY")
        )
        if or_key:
            return AIProvider.OPENROUTER
        return AIProvider.LOCAL_WHISPER

    def _get_google_client(self):
        if self._google_client is None:
            with self._init_lock:
                if self._google_client is None:
                    from google import genai
                    self._google_client = genai.Client(api_key=self.gemini_api_key)
        return self._google_client

    # ─── File Session Management ─────────────────────────────────────────

    def get_or_create_session(self, video_path: str) -> FileSession:
        """
        Get existing file session or upload video and create new one.

        Upload once, reuse for all subsequent queries against the same video.
        """
        abs_path = str(Path(video_path).resolve())

        with self._session_lock:
            session = self._sessions.get(abs_path)
            if session and not session.is_expired:
                logger.info(
                    "Reusing file session for %s (age: %.1f min, queries: %d)",
                    Path(video_path).name, session.age_minutes, session.query_count,
                )
                return session

            # Clean up expired session if any
            if session and session.is_expired:
                self._cleanup_session(session)

        # Upload new file (outside lock — may take time)
        session = self._upload_video(video_path)

        with self._session_lock:
            self._sessions[abs_path] = session

        return session

    def _upload_video(self, video_path: str) -> FileSession:
        """Upload video to Gemini File API and wait until ACTIVE."""
        from google.genai import types

        client = self._get_google_client()
        logger.info("Uploading video to Gemini File API: %s", video_path)

        video_file = client.files.upload(
            file=video_path,
            config=types.UploadFileConfig(
                display_name=Path(video_path).stem,
            ),
        )

        # Poll until processing complete
        max_wait = self.timeout
        waited = 0
        while getattr(video_file.state, 'name', str(video_file.state)) == "PROCESSING" and waited < max_wait:
            time.sleep(3)
            waited += 3
            video_file = client.files.get(name=video_file.name)

        state_name = getattr(video_file.state, 'name', str(video_file.state))
        if state_name not in ("ACTIVE", "State.ACTIVE"):
            raise RuntimeError(f"Gemini file processing failed: state={state_name}")

        logger.info("Video uploaded and ACTIVE: %s (waited %ds)", video_file.name, waited)

        return FileSession(
            video_path=str(Path(video_path).resolve()),
            file_name=video_file.name,
            file_uri=video_file.uri,
            mime_type=video_file.mime_type or "video/mp4",
            created_at=time.time(),
            ttl_seconds=self.session_ttl,
        )

    def close_session(self, video_path: str) -> None:
        """Explicitly close a file session and delete the remote file."""
        abs_path = str(Path(video_path).resolve())
        with self._session_lock:
            session = self._sessions.pop(abs_path, None)
        if session:
            self._cleanup_session(session)

    def _cleanup_session(self, session: FileSession) -> None:
        """Delete remote file — non-fatal if it fails."""
        try:
            client = self._get_google_client()
            client.files.delete(name=session.file_name)
            logger.info("Deleted remote file: %s", session.file_name)
        except Exception as exc:
            logger.debug("Failed to delete remote file %s: %s", session.file_name, exc)

    # ─── Cache ───────────────────────────────────────────────────────────

    def _cache_key(self, video_path: str, pass_name: str, model_name: str = "") -> str:
        p = Path(video_path)
        mtime = p.stat().st_mtime if p.exists() else 0
        target_model = model_name or self.gemini_model
        raw = f"{video_path}:{mtime}:{pass_name}:{target_model}"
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

    # ─── Cost Tracking (real usage_metadata) ─────────────────────────────

    def _load_daily_spend(self) -> float:
        spend_file = self.cache_dir / f"spend_{time.strftime('%Y%m%d')}.json"
        if spend_file.exists():
            try:
                return json.loads(spend_file.read_text()).get("total", 0.0)
            except (json.JSONDecodeError, OSError):
                pass
        return 0.0

    def _track_cost_from_response(self, response, pass_name: str, model_name: str = "") -> Dict[str, Any]:
        """Extract real cost from Gemini response usage_metadata based on model tier."""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0

        # Model tier pricing
        if "flash" in (model_name or self.flash_model).lower():
            # Flash pricing: $0.075/M input, $0.30/M output
            cost = (input_tokens / 1_000_000) * 0.075 + (output_tokens / 1_000_000) * 0.30
        else:
            # Pro pricing: $1.25/M input, $10/M output
            cost = (input_tokens / 1_000_000) * 1.25 + (output_tokens / 1_000_000) * 10.0

        with self._init_lock:
            self.daily_spend += cost
            self.call_count += 1
            current_spend = self.daily_spend
            total_calls = self.call_count

        spend_file = self.cache_dir / f"spend_{time.strftime('%Y%m%d')}.json"
        try:
            spend_file.write_text(json.dumps({
                "total": round(current_spend, 6),
                "calls": total_calls,
                "last_call": time.strftime("%H:%M:%S"),
                "last_pass": pass_name,
            }))
        except OSError:
            pass

        cost_info = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost, 6),
            "daily_total_usd": round(current_spend, 4),
        }
        logger.info(
            "Pass '%s' (%s) cost: $%.5f (%d in + %d out tokens) — daily: $%.2f/$%.2f",
            pass_name, model_name or self.gemini_model, cost, input_tokens, output_tokens,
            current_spend, self.daily_cap,
        )
        return cost_info

    def _within_budget(self) -> bool:
        return self.daily_spend < self.daily_cap and self.call_count < self.max_calls

    # ─── Single Pass Execution ───────────────────────────────────────────

    def run_pass(
        self,
        session: FileSession,
        pass_name: str,
        prompt: str,
        schema: Type[BaseModel],
        model_override: Optional[str] = None,
        max_retries: int = 2,
    ) -> tuple[Optional[BaseModel], Dict[str, Any]]:
        """
        Execute a single analysis pass with Pydantic schema enforcement.

        Returns:
            (parsed_result, cost_info) — parsed_result is None on failure
        """
        target_model = model_override or self.gemini_model

        # Check cache first
        cache_key = self._cache_key(session.video_path, pass_name, model_name=target_model)
        cached = self._read_cache(cache_key)
        if cached:
            logger.info("Cache hit for pass '%s' (%s) on %s", pass_name, target_model, Path(session.video_path).name)
            try:
                return schema.model_validate(cached), {"cached": True, "cost_usd": 0.0}
            except Exception:
                pass  # Stale cache — re-run

        if not self._within_budget():
            logger.warning("Budget exceeded — skipping pass '%s'", pass_name)
            return None, {"error": "budget_exceeded", "cost_usd": 0.0}

        from google.genai import types

        client = self._get_google_client()

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Running pass '%s' (%s, attempt %d/%d) on %s",
                    pass_name, target_model, attempt, max_retries, Path(session.video_path).name,
                )

                response = client.models.generate_content(
                    model=target_model,
                    contents=[
                        types.Content(
                            parts=[
                                types.Part.from_uri(
                                    file_uri=session.file_uri,
                                    mime_type=session.mime_type,
                                ),
                                types.Part.from_text(text=prompt),
                            ]
                        )
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )

                session.query_count += 1

                # Track real cost based on model tier
                cost_info = self._track_cost_from_response(response, pass_name, model_name=target_model)

                # Parse with Pydantic — SDK already enforced the schema
                if hasattr(response, 'parsed') and response.parsed is not None:
                    result = response.parsed
                else:
                    # Fallback: parse text manually
                    raw = json.loads(response.text)
                    result = schema.model_validate(raw)

                # Cache successful result
                self._write_cache(cache_key, result.model_dump())

                return result, cost_info

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Pass '%s' (%s) attempt %d failed: %s",
                    pass_name, target_model, attempt, exc,
                )
                if attempt < max_retries:
                    time.sleep(2 ** attempt)  # Exponential backoff

        return None, {"error": str(last_error), "cost_usd": 0.0}

    # ─── Multi-Pass Orchestration ────────────────────────────────────────

    def analyze_video(
        self,
        video_path: str,
        progress_callback: Optional[Any] = None,
    ) -> "VideoIntelligenceReport":
        """
        Full video intelligence analysis — 4 passes, assembled into report.

        - Passes 1 (transcription), 2 (scenes), and 4 (technical QC) run concurrently in parallel
          using the high-speed `flash_model`.
        - Pass 3 (editorial intelligence) runs after Pass 1 completes using the deep reasoning `gemini_model` (Pro).

        Args:
            video_path: Path to video file.
            progress_callback: Optional callable(pass_name, status, data) for progress updates.
        """
        from concurrent.futures import ThreadPoolExecutor
        from src.ai.video_intelligence import (
            EditorialSchema,
            PassResult,
            ScenesSchema,
            TechnicalQCSchema,
            TranscriptSchema,
            VideoIntelligenceReport,
        )

        report = VideoIntelligenceReport(
            video_path=video_path,
            provider=self.primary_provider.value,
            model=self.gemini_model,
            analyzed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        def _notify(pass_name: str, status: str, data: Any = None):
            if progress_callback:
                try:
                    progress_callback(pass_name, status, data)
                except Exception:
                    pass

        # Check provider availability
        if self.primary_provider == AIProvider.LOCAL_WHISPER:
            logger.warning("No cloud AI available — returning empty report")
            return report

        if self.primary_provider == AIProvider.OPENROUTER:
            return self._analyze_via_openrouter(video_path, report, _notify)

        # ── Google Direct: Upload once, query many ──

        try:
            _notify("upload", "started")
            session = self.get_or_create_session(video_path)
            report.file_session_name = session.file_name
            _notify("upload", "completed", session.to_dict())
        except Exception as exc:
            logger.error("Failed to upload video: %s", exc)
            _notify("upload", "failed", str(exc))
            return report

        start = time.time()

        # ── Parallel Phase: Passes 1 (transcription), 2 (scenes), 4 (technical_qc) ──
        # All three independent passes run simultaneously in parallel worker threads using Flash model
        _notify("transcription", "started")
        _notify("scenes", "started")
        _notify("technical_qc", "started")

        def _do_pass1():
            t = time.time()
            res, cost = self.run_pass(
                session, "transcription",
                PASS_PROMPTS["transcription"],
                TranscriptSchema,
                model_override=self.flash_model,
            )
            return ("transcription", res, cost, round(time.time() - t, 2))

        def _do_pass2():
            t = time.time()
            res, cost = self.run_pass(
                session, "scenes",
                PASS_PROMPTS["scenes"],
                ScenesSchema,
                model_override=self.flash_model,
            )
            return ("scenes", res, cost, round(time.time() - t, 2))

        def _do_pass4():
            t = time.time()
            res, cost = self.run_pass(
                session, "technical_qc",
                PASS_PROMPTS["technical_qc"],
                TechnicalQCSchema,
                model_override=self.flash_model,
            )
            return ("technical_qc", res, cost, round(time.time() - t, 2))

        with ThreadPoolExecutor(max_workers=3) as executor:
            fut1 = executor.submit(_do_pass1)
            fut2 = executor.submit(_do_pass2)
            fut4 = executor.submit(_do_pass4)

            _, pass1_result, pass1_cost, dur1 = fut1.result()
            _, pass2_result, pass2_cost, dur2 = fut2.result()
            _, pass4_result, pass4_cost, dur4 = fut4.result()

        # Record Pass 1 (transcription)
        p1 = PassResult(
            pass_name="transcription",
            status="completed" if pass1_result else "failed",
            duration_s=dur1,
            input_tokens=pass1_cost.get("input_tokens", 0),
            output_tokens=pass1_cost.get("output_tokens", 0),
            cost_usd=pass1_cost.get("cost_usd", 0.0),
            error=pass1_cost.get("error"),
        )
        report.passes.append(p1)
        if pass1_result:
            report.merge_transcript(pass1_result)
        _notify("transcription", p1.status, pass1_cost)

        # Record Pass 2 (scenes)
        p2 = PassResult(
            pass_name="scenes",
            status="completed" if pass2_result else "failed",
            duration_s=dur2,
            input_tokens=pass2_cost.get("input_tokens", 0),
            output_tokens=pass2_cost.get("output_tokens", 0),
            cost_usd=pass2_cost.get("cost_usd", 0.0),
            error=pass2_cost.get("error"),
        )
        report.passes.append(p2)
        if pass2_result:
            report.merge_scenes(pass2_result)
        _notify("scenes", p2.status, pass2_cost)

        # Record Pass 4 (technical_qc)
        p4 = PassResult(
            pass_name="technical_qc",
            status="completed" if pass4_result else "failed",
            duration_s=dur4,
            input_tokens=pass4_cost.get("input_tokens", 0),
            output_tokens=pass4_cost.get("output_tokens", 0),
            cost_usd=pass4_cost.get("cost_usd", 0.0),
            error=pass4_cost.get("error"),
        )
        report.passes.append(p4)
        if pass4_result:
            report.merge_technical_qc(pass4_result)
        _notify("technical_qc", p4.status, pass4_cost)

        # ── Pass 3: Editorial (depends on Pass 1 transcript) ──
        # Uses Pro model for deep narrative & editorial reasoning
        t3 = time.time()
        _notify("editorial", "started")
        transcript_text = ""
        if pass1_result:
            transcript_text = "\n".join(
                f"[{seg.t0:.1f}-{seg.t1:.1f}] {seg.speaker or 'Speaker'}: {seg.text}"
                for seg in pass1_result.segments
            )
        editorial_prompt = PASS_PROMPTS["editorial"].format(
            transcript_text=transcript_text or "(Transcript unavailable — analyze from video/audio directly)"
        )
        pass3_result, pass3_cost = self.run_pass(
            session, "editorial",
            editorial_prompt,
            EditorialSchema,
            model_override=self.gemini_model,  # Pro model
        )
        p3 = PassResult(
            pass_name="editorial",
            status="completed" if pass3_result else "failed",
            duration_s=round(time.time() - t3, 2),
            input_tokens=pass3_cost.get("input_tokens", 0),
            output_tokens=pass3_cost.get("output_tokens", 0),
            cost_usd=pass3_cost.get("cost_usd", 0.0),
            error=pass3_cost.get("error"),
        )
        report.passes.append(p3)
        if pass3_result:
            report.merge_editorial(pass3_result)
        _notify("editorial", p3.status, pass3_cost)

        elapsed = time.time() - start
        logger.info(
            "Video intelligence complete: %d/%d passes succeeded in %.1fs — cost: $%.4f",
            len(report.successful_passes),
            len(report.passes),
            elapsed,
            report.total_cost_usd,
        )

        return report

    # ─── Transcription Shortcut ──────────────────────────────────────────

    def transcribe(
        self,
        video_path: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transcribe-only — runs Pass 1 and returns legacy transcript dict.

        For Kurdish/Arabic content, strongly preferred over faster-whisper.
        """
        from src.ai.video_intelligence import TranscriptSchema

        if self.primary_provider == AIProvider.LOCAL_WHISPER:
            return {"_skipped": True, "_error": "no_cloud_provider"}

        prompt = PASS_PROMPTS["transcription"]
        if language and language != "auto":
            prompt += f"\n\nThe primary spoken language is: {language}."

        try:
            session = self.get_or_create_session(video_path)
            result, cost = self.run_pass(session, f"transcribe_{language or 'auto'}", prompt, TranscriptSchema)

            if result:
                return {
                    "language": result.language,
                    "segments": [seg.model_dump() for seg in result.segments],
                    "meta": {
                        "provider": self.primary_provider.value,
                        "model": self.gemini_model,
                        "cost_usd": cost.get("cost_usd", 0.0),
                    },
                }
        except Exception as exc:
            logger.warning("Gemini transcription failed: %s", exc)

        return {"_skipped": True, "_error": "transcription_failed"}

    # ─── OpenRouter Fallback ─────────────────────────────────────────────

    def _analyze_via_openrouter(
        self,
        video_path: str,
        report: "VideoIntelligenceReport",
        notify: Any,
    ) -> "VideoIntelligenceReport":
        """
        Fallback: send 10-15 keyframes + local Whisper transcript to OpenRouter.

        Inferior to native video analysis but still useful.
        """
        try:
            from src.ops.openrouter import get_client

            orc = get_client(self.config)
            if not orc.enabled:
                logger.warning("OpenRouter disabled — returning empty report")
                return report

            # Extract more keyframes than before (10-15 vs 3)
            keyframes = self._extract_keyframes(video_path, max_frames=12)

            # Get local Whisper transcript for context
            transcript_text = self._get_local_transcript(video_path)

            prompt = (
                "Analyze these video frames and transcript. Provide:\n"
                "1. Scene descriptions for each distinct visual segment\n"
                "2. Key emotional moments\n"
                "3. Chapter suggestions\n"
                "4. Sections to cut (dead air, repetition)\n"
                "5. B-roll suggestions with search queries\n"
                "6. Editorial advice\n\n"
                f"TRANSCRIPT:\n{transcript_text or '(unavailable)'}\n\n"
                "Return as JSON."
            )

            notify("openrouter_analysis", "started")
            result = orc.json_chat(
                model=orc.vision_model,
                system="You are a professional video editor's AI assistant.",
                user=prompt,
                images=keyframes,
            )

            if not result.get("_skipped"):
                # Best-effort merge of unstructured response
                report.editorial_notes = result.get("editorial_notes", result.get("advice", ""))
                notify("openrouter_analysis", "completed")
            else:
                notify("openrouter_analysis", "failed")

        except Exception as exc:
            logger.warning("OpenRouter fallback failed: %s", exc)
            notify("openrouter_analysis", "failed", str(exc))

        return report

    @staticmethod
    def _extract_keyframes(video_path: str, max_frames: int = 12) -> List[str]:
        """Extract evenly-spaced keyframes as base64 JPEG strings."""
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

            timestamps = [duration * (i + 1) / (max_frames + 1) for i in range(max_frames)]
            frames_b64 = []

            for ts in timestamps:
                try:
                    container.seek(int(ts * 1_000_000))
                    for frame in container.decode(stream):
                        img = frame.to_image()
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
            logger.warning("Failed to extract keyframes: %s", exc)
            return []

    @staticmethod
    def _get_local_transcript(video_path: str) -> str:
        """Get local Whisper transcript for OpenRouter context."""
        try:
            from src.ops.transcribe import get_transcriber
            transcriber = get_transcriber()
            result = transcriber.transcribe_video(video_path)
            if isinstance(result, tuple):
                transcript, _ = result
            else:
                transcript = result
            return "\n".join(
                f"[{seg.get('t0', 0):.1f}s] {seg.get('text', '')}"
                for seg in transcript.get("segments", [])
            )
        except Exception:
            return ""

    # ─── Convenience Methods ─────────────────────────────────────────────

    def describe_scenes(self, video_path: str) -> List[Dict[str, Any]]:
        report = self.analyze_video(video_path)
        return [s.model_dump() for s in report.scenes]

    def detect_key_moments(self, video_path: str) -> List[Dict[str, Any]]:
        report = self.analyze_video(video_path)
        return [km.model_dump() for km in report.key_moments]

    def suggest_cuts(self, video_path: str) -> List[Dict[str, Any]]:
        report = self.analyze_video(video_path)
        return [cs.model_dump() for cs in report.cut_suggestions]

    def generate_chapters(self, video_path: str) -> List[Dict[str, Any]]:
        report = self.analyze_video(video_path)
        return [ch.model_dump() for ch in report.chapters]

    def suggest_broll(self, video_path: str) -> List[Dict[str, Any]]:
        report = self.analyze_video(video_path)
        return [br.model_dump() for br in report.broll_suggestions]

    def assess_audio_quality(self, video_path: str) -> Dict[str, Any]:
        report = self.analyze_video(video_path)
        return report.audio_quality.model_dump() if report.audio_quality else {}

    def get_editorial_notes(self, video_path: str) -> str:
        report = self.analyze_video(video_path)
        return report.editorial_notes

    def sanity_check(self) -> Dict[str, Any]:
        return {
            "provider": self.primary_provider.value,
            "model": self.gemini_model,
            "gemini_key_set": bool(self.gemini_api_key),
            "daily_spend": self.daily_spend,
            "daily_cap": self.daily_cap,
            "calls": self.call_count,
            "active_sessions": len(self._sessions),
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
