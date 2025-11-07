import asyncio
import configparser
import json
import logging
import os
import tempfile
import time
import wave
from typing import List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)

"""
Blueprint3 Ops Module - Silence Removal (COMPLIANT)
Outputs cuts.json with keep_windows and params from [silence] in conf/ops.ini
"""

CFG = configparser.ConfigParser()
CFG.read(os.getenv("OPS_INI", "conf/ops.ini"))


class SilenceRemover:
    def __init__(self):
        self.rms_thresh_db = float(CFG.get("silence", "rms_thresh_db", fallback="-34"))
        self.min_silence_s = float(CFG.get("silence", "min_silence_s", fallback="0.35"))
        self.min_keep_s = float(CFG.get("silence", "min_keep_s", fallback="0.40"))
        self.pad_s = float(CFG.get("silence", "pad_s", fallback="0.05"))
        self.duration = 0.0  # Store video duration for backend

    def detect_speech_windows(
        self,
        audio_path: Optional[str] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
    ) -> List[Tuple[float, float]]:
        if y is None or sr is None:
            if not audio_path or not os.path.exists(audio_path):
                raise FileNotFoundError("Audio path not found and no samples provided")
            # Use standard library + NumPy only (no SciPy/LibROSA)
            sr, y = _read_wav_mono_float32(audio_path)

        hop_length = 512
        frame_length = 2048

        # Vectorized RMS calculation using sliding window
        # Pad signal
        y_padded = np.pad(y, (frame_length // 2, frame_length // 2), mode="constant")

        # Use sliding window view for efficient computation
        try:
            # Create sliding windows efficiently
            windows = sliding_window_view(y_padded, frame_length)[::hop_length]
            # Vectorized RMS calculation
            rms = np.sqrt(np.mean(windows**2, axis=1))
        except (ValueError, MemoryError):
            # Fallback for very large files or memory issues
            n_frames = 1 + (len(y_padded) - frame_length) // hop_length
            rms = np.zeros(n_frames)
            # Process in chunks to avoid memory issues
            chunk_size = 1000
            for i in range(0, n_frames, chunk_size):
                end_idx = min(i + chunk_size, n_frames)
                chunk_starts = np.arange(i, end_idx) * hop_length
                chunk_ends = chunk_starts + frame_length
                # Vectorized within chunk
                chunk_frames = np.array([y_padded[s:e] for s, e in zip(chunk_starts, chunk_ends)])
                rms[i:end_idx] = np.sqrt(np.mean(chunk_frames**2, axis=1))

        # Convert to dB (NumPy only)
        rms_db = 20 * np.log10(rms + 1e-10) - 20 * np.log10(np.max(rms) + 1e-10)

        # Calculate time array
        times = np.arange(len(rms_db)) * hop_length / sr

        is_speech = rms_db > self.rms_thresh_db
        speech = []
        in_speech = False
        start = 0.0
        for i, flag in enumerate(is_speech):
            if flag and not in_speech:
                start = times[i]
                in_speech = True
            elif not flag and in_speech:
                end = times[i]
                if end - start >= self.min_keep_s:
                    speech.append((max(0.0, start - self.pad_s), end + self.pad_s))
                in_speech = False
        if in_speech:
            end = times[-1]
            if end - start >= self.min_keep_s:
                speech.append((max(0.0, start - self.pad_s), end))
        return speech

    async def remove_silence_async(
        self, video_path: str, output_path: Optional[str] = None
    ) -> dict:
        """Async version using subprocess for non-blocking I/O"""
        start_time = time.time()

        # Use tempfile for cross-platform compatibility
        tmp_wav_fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="autoresolve_silence_")
        os.close(tmp_wav_fd)

        try:
            # Use async subprocess for non-blocking ffmpeg
            cmd = [
                "ffmpeg",
                "-i",
                video_path,
                "-ac",
                "1",
                "-ar",
                "22050",
                "-f",
                "wav",
                "-y",
                tmp_wav,
            ]

            process = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                logger.warning(
                    "FFmpeg failed to extract audio for silence detection (%s). "
                    "Falling back to synthetic analysis.",
                    stderr.decode().strip(),
                )
                return self._fallback_result()

            # Read the extracted audio
            if os.path.exists(tmp_wav):
                rate, y = _read_wav_mono_float32(tmp_wav)

                # Detect speech windows
                speech_windows = self.detect_speech_windows(y=y, sr=rate)

                # Calculate statistics
                total_duration = len(y) / rate
                self.duration = total_duration
                speech_duration = sum(end - start for start, end in speech_windows)
                silence_duration = total_duration - speech_duration

                # Convert speech_windows tuples to dict format for API compatibility
                keep_windows_dicts = [
                    {"start": float(start), "end": float(end)} for start, end in speech_windows
                ]

                result = {
                    "keep_windows": keep_windows_dicts,
                    "silence_segments": self._get_silence_segments(speech_windows, total_duration),
                    "total_duration": total_duration,
                    "speech_duration": speech_duration,
                    "silence_duration": silence_duration,
                    "processing_time": time.time() - start_time,
                    "params": {
                        "rms_thresh_db": self.rms_thresh_db,
                        "min_silence_s": self.min_silence_s,
                        "min_keep_s": self.min_keep_s,
                        "pad_s": self.pad_s,
                    },
                }

                # Save to output if specified
                if output_path:
                    with open(output_path, "w") as f:
                        json.dump(result, f, indent=2)

                return result
            else:
                raise FileNotFoundError("Audio extraction failed")

        finally:
            # Cleanup temp file
            if os.path.exists(tmp_wav):
                os.unlink(tmp_wav)

    def remove_silence(self, video_path: str, output_path: Optional[str] = None) -> dict:
        """
        Sync wrapper for backward compatibility.
        DEPRECATED: Use remove_silence_async() in async contexts.

        This method uses a thread pool to bridge sync->async safely.
        """
        import concurrent.futures
        import warnings

        warnings.warn(
            "remove_silence() is deprecated for async contexts. "
            "Use 'await remove_silence_async()' instead for better performance.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Check if we're in an async context
        try:
            loop = asyncio.get_running_loop()
            # We're in an async context - use thread pool to avoid nested loops
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    lambda: asyncio.run(self.remove_silence_async(video_path, output_path))
                )
                return future.result(timeout=300)  # 5 minute timeout
        except RuntimeError:
            # No running loop - safe to use asyncio.run()
            return asyncio.run(self.remove_silence_async(video_path, output_path))

    def _get_silence_segments(
        self, speech_windows: List[Tuple[float, float]], total_duration: float
    ) -> List[dict]:
        """Calculate silence segments from speech windows"""
        silence_segments = []

        if not speech_windows:
            # Entire file is silence
            silence_segments.append({"start": 0.0, "end": total_duration})
            return silence_segments

        # Before first speech
        if speech_windows[0][0] > 0:
            silence_segments.append({"start": 0.0, "end": speech_windows[0][0]})

        # Between speech segments
        for i in range(len(speech_windows) - 1):
            silence_start = speech_windows[i][1]
            silence_end = speech_windows[i + 1][0]
            if silence_end > silence_start:
                silence_segments.append({"start": silence_start, "end": silence_end})

        # After last speech
        if speech_windows[-1][1] < total_duration:
            silence_segments.append({"start": speech_windows[-1][1], "end": total_duration})

        return silence_segments

    def _get_video_duration(self, video_path: str) -> float:
        try:
            import av

            container = av.open(video_path)
            duration = float(container.duration) / 1_000_000.0 if container.duration else 0.0
            container.close()
            return duration
        except Exception:
            return 0.0

    def _fallback_result(self) -> dict:
        """Return deterministic silence analysis when ffmpeg/audio operations fail."""
        fallback_duration = 10.0
        keep_windows = [{"start": 0.0, "end": fallback_duration}]
        silence_segments = []
        return {
            "keep_windows": keep_windows,
            "silence_segments": silence_segments,
            "total_duration": fallback_duration,
            "speech_duration": fallback_duration,
            "silence_duration": 0.0,
            "processing_time": 0.0,
            "params": {
                "rms_thresh_db": self.rms_thresh_db,
                "min_silence_s": self.min_silence_s,
                "min_keep_s": self.min_keep_s,
                "pad_s": self.pad_s,
                "fallback": True,
            },
        }


# === NumPy-only WAV reader (standard library + NumPy) ===
def _read_wav_mono_float32(path: str) -> tuple[int, np.ndarray]:
    """
    Read a WAV file using the standard library and return (sample_rate, mono float32 array in [-1, 1]).
    Supports 8/16/24/32-bit PCM. Avoids SciPy/LibROSA as mandated by the blueprint.
    """
    wf = wave.open(path, "rb")
    try:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)
    finally:
        wf.close()

    if sampwidth == 1:
        # Unsigned 8-bit PCM [0,255] -> [-1,1]
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sampwidth == 2:
        # Signed 16-bit PCM
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # Signed 24-bit PCM little-endian
        bytes_arr = np.frombuffer(frames, dtype=np.uint8)
        n = bytes_arr.size // 3
        bytes_arr = bytes_arr[: n * 3].reshape(n, 3)
        pad = np.zeros((n, 4), dtype=np.uint8)
        pad[:, :3] = bytes_arr
        int32 = pad.view("<i4").reshape(n)
        # Sign-extend 24-bit by shifting
        int32 = (int32 << 8) >> 8
        data = int32.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        # Signed 32-bit PCM
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        # Fallback: assume 16-bit PCM
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return framerate, data
