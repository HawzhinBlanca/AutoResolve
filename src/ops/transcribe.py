import logging
import threading

logger = logging.getLogger(__name__)

"""
Blueprint3 Ops Module - Transcription (COMPLIANT)
Uses faster-whisper per blueprint, reads [transcribe] from conf/ops.ini,
and emits exact schema: {"language":"en","segments":[{"t0":...}],"meta":{"rtf":...}}
"""
import configparser
import os
import time
from typing import Optional

from faster_whisper import WhisperModel

CFG = configparser.ConfigParser()
CFG.read(os.getenv("OPS_INI", "conf/ops.ini"))


class Transcriber:
    def __init__(
        self, model: str | None = None, compute_type: str | None = None, device: str | None = None
    ):
        # Resolve config
        model_name = model or CFG.get("transcribe", "model", fallback="medium")
        compute = compute_type or CFG.get("transcribe", "compute_type", fallback="int8")

        # Device auto
        if device is None:
            try:
                import torch

                if torch.backends.mps.is_available():
                    device = "mps"
                elif torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"
            except Exception:
                device = "cpu"

        self.device = device
        self.model_name = model_name
        self.compute_type = compute
        self.model = WhisperModel(
            model_name, device=("cpu" if device == "mps" else device), compute_type=compute
        )

    def transcribe_video(self, media_path: str, output_path: str | None = None):
        start_time = time.time()

        # Get duration using PyAV
        try:
            import av

            container = av.open(media_path)
            duration = float(container.duration) / 1_000_000.0 if container.duration else 0.0
            container.close()
        except Exception:
            duration = 0.0

        # Run transcription
        segments, info = self.model.transcribe(
            media_path,
            vad_filter=CFG.getboolean("transcribe", "vad", fallback=True),
            language=(
                None
                if CFG.get("transcribe", "lang", fallback="auto") == "auto"
                else CFG.get("transcribe", "lang")
            ),
        )

        # Gather segments
        seg_list = []
        for s in segments:
            # Extract raw metrics from faster-whisper when available
            avg_logprob = None
            try:
                avg_logprob = float(getattr(s, "avg_logprob"))
            except Exception:
                avg_logprob = None

            # Compute conservative confidence from avg_logprob if available
            confidence = None
            if avg_logprob is not None:
                import math

                # Map avg_logprob (~-5..0) to 0..1 via sigmoid with mild gain
                confidence = 1.0 / (1.0 + math.exp(-avg_logprob * 2.0))

            item = {
                "t0": float(getattr(s, "start", 0.0) or 0.0),
                "t1": float(getattr(s, "end", 0.0) or 0.0),
                "text": (getattr(s, "text", "") or "").strip(),
            }
            if avg_logprob is not None:
                item["avg_logprob"] = float(avg_logprob)
            if confidence is not None:
                item["confidence"] = float(confidence)
            seg_list.append(item)

        elapsed = time.time() - start_time
        rtf = (elapsed / duration) if duration > 0 else float("inf")

        transcript = {
            "language": getattr(info, "language", ""),
            "segments": seg_list,
            "meta": {"rtf": float(rtf), "model": f"{self.model_name}-{self.compute_type}"},
        }

        # Persist if requested
        if output_path:
            import json

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(transcript, f, indent=2)

        metrics = {
            "duration_s": duration,
            "processing_time_s": elapsed,
            "realtime_ratio": rtf,
            "device": self.device,
        }

        return transcript, metrics


_TRANSCRIBER_LOCK = threading.Lock()
_TRANSCRIBER_INSTANCE: Optional[Transcriber] = None


def get_transcriber() -> Transcriber:
    """Return singleton Transcriber instance."""
    global _TRANSCRIBER_INSTANCE
    if _TRANSCRIBER_INSTANCE is None:
        with _TRANSCRIBER_LOCK:
            if _TRANSCRIBER_INSTANCE is None:
                logger.info("Loading Whisper model (one-time initialization)...")
                _TRANSCRIBER_INSTANCE = Transcriber()
    return _TRANSCRIBER_INSTANCE


def _should_use_gemini(language: str | None = None) -> bool:
    """
    Determine if Gemini should be used for transcription.

    Prefers Gemini for Kurdish, Arabic, Persian, or when no language is specified
    and a Gemini API key is available.
    """
    from src.ops.gemini_client import GEMINI_PREFERRED_LANGUAGES

    # If language is explicitly Kurdish/Arabic/Persian, prefer Gemini
    if language and language.lower() in GEMINI_PREFERRED_LANGUAGES:
        return True

    # Check if Gemini is available at all
    try:
        from src.ops.gemini_client import get_gemini_client

        client = get_gemini_client()
        return client.primary_provider.value != "local_whisper"
    except Exception:
        return False


def transcribe_audio(
    video_path: str,
    output_path: str | None = None,
    language: str | None = None,
    provider: str = "auto",
    **kwargs,
) -> dict:
    """
    Transcribe audio with intelligent provider selection.

    Args:
        video_path: Path to video/audio file.
        output_path: Optional JSON output path.
        language: Language code (e.g., 'ku', 'ar', 'en'). None = auto-detect.
        provider: 'auto' (smart selection), 'gemini' (force Gemini), 'whisper' (force local).

    Returns:
        Transcript dict with {language, segments: [{t0, t1, text, confidence}], meta}.
    """
    use_gemini = False

    if provider == "gemini":
        use_gemini = True
    elif provider == "whisper":
        use_gemini = False
    else:  # auto
        use_gemini = _should_use_gemini(language)

    if use_gemini:
        try:
            from src.ops.gemini_client import get_gemini_client

            logger.info("Transcribing with Gemini (language=%s): %s", language, video_path)
            client = get_gemini_client()
            transcript = client.transcribe(video_path, language=language)

            if not transcript.get("_skipped"):
                # Persist if requested
                if output_path:
                    import json as _json

                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    with open(output_path, "w") as f:
                        _json.dump(transcript, f, indent=2, ensure_ascii=False)
                return transcript

            logger.warning("Gemini transcription skipped, falling back to Whisper: %s", transcript)
        except Exception as exc:
            logger.warning("Gemini transcription failed, falling back to Whisper: %s", exc)

    # Fall back to local faster-whisper
    logger.info("Transcribing with faster-whisper: %s", video_path)
    transcriber = get_transcriber()
    result = transcriber.transcribe_video(video_path, output_path)
    if isinstance(result, tuple):
        transcript, _metrics = result
    else:
        transcript = result
    return transcript


def transcribe_cli():
    import argparse

    parser = argparse.ArgumentParser(description="Transcribe media to JSON (blueprint schema)")
    parser.add_argument("--audio", required=True, help="Video/audio file path")
    parser.add_argument("--out", required=True, help="Output JSON file path")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "whisper"],
        default="auto",
        help="Transcription provider (default: auto)",
    )
    parser.add_argument("--language", default=None, help="Language code (e.g., ku, ar, en)")
    args = parser.parse_args()

    if args.provider == "whisper" or (args.provider == "auto" and not _should_use_gemini(args.language)):
        transcriber = Transcriber()
        transcript, metrics = transcriber.transcribe_video(args.audio, args.out)
        logger.info(
            "Transcription complete (whisper): duration=%.1fs processing=%.1fs rtf=%.2fx segments=%d",
            metrics.get("duration_s", 0.0),
            metrics.get("processing_time_s", 0.0),
            metrics.get("realtime_ratio", 0.0),
            len(transcript["segments"]),
        )
    else:
        transcript = transcribe_audio(
            args.audio, output_path=args.out, language=args.language, provider=args.provider
        )
        logger.info(
            "Transcription complete (gemini): segments=%d language=%s",
            len(transcript.get("segments", [])),
            transcript.get("language", "unknown"),
        )


if __name__ == "__main__":
    transcribe_cli()

