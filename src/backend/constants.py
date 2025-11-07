"""
Backend Constants - AutoResolve V5.0
APPLE-GRADE: Centralized configuration constants

Fixes:
- Duplicate constants across modules
- Magic numbers throughout code
- Inconsistent configuration

Architecture:
- Single source of truth
- Type-safe configuration
- Environment-aware defaults
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Set

# =============================================================================
# ENVIRONMENT & PATHS
# =============================================================================

ENVIRONMENT = os.getenv("ENVIRONMENT", "dev")
IS_PRODUCTION = ENVIRONMENT in {"prod", "production"}
IS_DEVELOPMENT = ENVIRONMENT in {"dev", "development"}

# Base directory (configurable via env)
BASE_DIR = Path(os.getenv("AUTORESOLVE_BASE_DIR", str(Path.cwd()))).resolve()

# Directory paths
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))).resolve()
EXPORT_DIR = Path(os.getenv("EXPORT_DIR", str(BASE_DIR / "exports"))).resolve()
CACHE_DIR = Path(os.getenv("CACHE_DIR", str(BASE_DIR / "cache"))).resolve()
TEMP_DIR = Path(os.getenv("TEMP_DIR", tempfile.gettempdir())).resolve()
STATIC_DIR = BASE_DIR / "static"


# =============================================================================
# SECURITY CONSTANTS
# =============================================================================

# Request size limits
MAX_FIELD_SIZE = 50 * 1024  # 50KB per field
MAX_REQUEST_SIZE = 500 * 1024  # 500KB total request
MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500MB for video uploads
MAX_FILENAME_LENGTH = 255

# JWT Configuration
JWT_SECRET_MIN_LENGTH = 32
JWT_SECRET_MIN_ENTROPY_BITS = 128
JWT_ACCESS_TOKEN_TTL = 3600  # 1 hour
JWT_REFRESH_TOKEN_TTL = 86400 * 7  # 7 days
JWT_ALGORITHM = "HS256"

# Rate limiting
RATE_LIMIT_REQUESTS_PER_MINUTE = 60
RATE_LIMIT_UPLOAD_PER_HOUR = 10
RATE_LIMIT_BURST_SIZE = 10
RATE_LIMIT_PIPELINE_PER_MINUTE = 10  # Pipeline start requests per minute
RATE_LIMIT_LOGIN_PER_MINUTE = 5  # Login attempts per minute
RATE_LIMIT_DOWNLOAD_PER_MINUTE = 5  # Download requests per minute
RATE_LIMIT_BUCKET_CLEANUP_MINUTES = 1  # Clean buckets older than this

# Authentication
MIN_PASSWORD_LENGTH = 8
BRUTE_FORCE_DELAY_SECONDS = 2

# Allowed file types
ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv"}

ALLOWED_MIME_TYPES: Set[str] = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "video/webm",
    "video/x-m4v",
    "video/x-flv",
}

# Security patterns (for validation)
SECURITY_COMMAND_INJECTION_PATTERNS = [
    "rm -rf",
    "sudo",
    "chmod",
    "passwd",
    "wget",
    "curl http",
    "exec(",
    "eval(",
    "system(",
    "shell_exec",
    "__import__",
    "DROP TABLE",
    "DELETE FROM",
    "UNION SELECT",
    "INSERT INTO",
]

SECURITY_PATH_TRAVERSAL_PATTERNS = [
    "../../../",
    "..\\..\\..\\",
    "/etc/passwd",
    "/etc/shadow",
    "C:\\Windows\\System32",
]

SECURITY_SCRIPT_INJECTION_PATTERNS = [
    "<script",
    "javascript:",
    "onload=",
    "onerror=",
    "eval(",
]

# Convenience aliases for backward compatibility
MAX_FIELD_SIZE_BYTES = MAX_FIELD_SIZE
MAX_REQUEST_SIZE_BYTES = MAX_REQUEST_SIZE
SECURITY_COMMAND_PATTERNS = SECURITY_COMMAND_INJECTION_PATTERNS
SECURITY_PATH_PATTERNS = SECURITY_PATH_TRAVERSAL_PATTERNS
SECURITY_SCRIPT_PATTERNS = SECURITY_SCRIPT_INJECTION_PATTERNS


# =============================================================================
# PERFORMANCE & RESOURCE LIMITS
# =============================================================================

# Task management
MAX_CONCURRENT_TASKS = 5
MAX_TASKS_IN_MEMORY = 1000
TASK_TTL_SECONDS = 86400  # 24 hours
TASK_CLEANUP_INTERVAL_SECONDS = 3600  # 1 hour

# WebSocket
MAX_WEBSOCKET_CONNECTIONS = 100
WEBSOCKET_PING_INTERVAL_SECONDS = 30
WEBSOCKET_PING_TIMEOUT_SECONDS = 10

# Memory limits
MAX_MEMORY_MB = 4096  # 4GB
MEMORY_WARNING_THRESHOLD_MB = 3072  # 3GB
MEMORY_CHECK_INTERVAL_SECONDS = 60

# Processing timeouts
FFPROBE_TIMEOUT_SECONDS = 30
PIPELINE_TIMEOUT_SECONDS = 3600  # 1 hour
SILENCE_DETECTION_TIMEOUT_SECONDS = 600  # 10 minutes


# =============================================================================
# AUDIO PROCESSING CONSTANTS
# =============================================================================

# Sample rates
AUDIO_SAMPLE_RATE = 48000  # Hz
AUDIO_SAMPLE_RATE_FALLBACK = 44100  # Hz

# Frame sizes
AUDIO_FRAME_LENGTH = 2048  # samples
AUDIO_HOP_LENGTH = 512  # samples
AUDIO_CHUNK_SIZE = 4096  # for streaming

# Silence detection
SILENCE_THRESHOLD_DB = -40.0  # dB
SILENCE_MIN_DURATION_MS = 500  # milliseconds
SILENCE_PADDING_MS = 100  # milliseconds

# Audio levels
TARGET_LOUDNESS_LUFS = -16.0  # Broadcast standard
MAX_PEAK_LEVEL_DB = -1.0
NORMALIZATION_HEADROOM_DB = 3.0


# =============================================================================
# VIDEO PROCESSING CONSTANTS
# =============================================================================

# Frame rates
VIDEO_FPS_DEFAULT = 30.0
VIDEO_FPS_CINEMATIC = 24.0
VIDEO_FPS_SMOOTH = 60.0

# Resolution presets
VIDEO_RESOLUTION_4K = (3840, 2160)
VIDEO_RESOLUTION_1080P = (1920, 1080)
VIDEO_RESOLUTION_720P = (1280, 720)
VIDEO_RESOLUTION_480P = (854, 480)

# Bitrates (in kbps)
VIDEO_BITRATE_4K = 25000
VIDEO_BITRATE_1080P = 8000
VIDEO_BITRATE_720P = 5000
VIDEO_BITRATE_480P = 2500

# Codec presets
VIDEO_CODEC_H264 = "h264"
VIDEO_CODEC_H265 = "h265"
VIDEO_CODEC_PRORES = "prores"


# =============================================================================
# TIMELINE CONSTANTS
# =============================================================================

# Clip durations
DEFAULT_CLIP_DURATION_SECONDS = 3.0
MIN_CLIP_DURATION_SECONDS = 0.5
MAX_CLIP_DURATION_SECONDS = 30.0

# Gap thresholds
MIN_GAP_DURATION_SECONDS = 0.5
MAX_GAP_DURATION_SECONDS = 10.0

# Track names
TRACK_VIDEO_PRIMARY = "V1"
TRACK_VIDEO_BROLL = "V2"
TRACK_AUDIO_PRIMARY = "A1"
TRACK_AUDIO_MUSIC = "A2"


# =============================================================================
# AI MODEL CONSTANTS
# =============================================================================

# OpenRouter / LLM
OPENROUTER_TIMEOUT_SECONDS = 30
OPENROUTER_MAX_RETRIES = 3
OPENROUTER_MAX_TOKENS = 4096

# Embeddings
EMBEDDING_DIMENSION = 512
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_CACHE_SIZE = 10000

# Scene detection
SCENE_DETECTION_THRESHOLD = 0.3
SCENE_MIN_DURATION_SECONDS = 2.0
SCENE_MAX_DURATION_SECONDS = 10.0


# =============================================================================
# HTTP & API CONSTANTS
# =============================================================================

# HTTP status codes (semantic names)
HTTP_OK = 200
HTTP_CREATED = 201
HTTP_ACCEPTED = 202
HTTP_NO_CONTENT = 204
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_UNPROCESSABLE_ENTITY = 422
HTTP_TOO_MANY_REQUESTS = 429
HTTP_INTERNAL_ERROR = 500
HTTP_SERVICE_UNAVAILABLE = 503

# CORS
CORS_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

# API versioning
API_VERSION = "v3.2.0"
API_PREFIX = "/api"


# =============================================================================
# LOGGING & MONITORING
# =============================================================================

# Log levels
LOG_LEVEL_PRODUCTION = "INFO"
LOG_LEVEL_DEVELOPMENT = "DEBUG"
LOG_LEVEL = LOG_LEVEL_PRODUCTION if IS_PRODUCTION else LOG_LEVEL_DEVELOPMENT

# Log formats
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Metrics
METRICS_COLLECTION_ENABLED = True
METRICS_EXPORT_INTERVAL_SECONDS = 60


# =============================================================================
# FEATURE FLAGS (V5.0)
# =============================================================================

FEATURE_AUTO_CAPTION_ENABLED = True
FEATURE_FAIRLIGHT_AUTOMATION_ENABLED = True
FEATURE_SMART_REFRAME_ENABLED = True
FEATURE_TEXT_BASED_EDITOR_ENABLED = True
FEATURE_COLOR_GRADING_ENABLED = True
FEATURE_SHOT_CLASSIFIER_ENABLED = True
FEATURE_ENHANCED_BROLL_ENABLED = True
FEATURE_ENHANCED_DUCKING_ENABLED = True
FEATURE_EXPORT_QUEUE_ENABLED = True
FEATURE_QUALITY_ANALYZER_ENABLED = True
FEATURE_PROJECT_MANAGER_ENABLED = True
FEATURE_MULTICAM_SMARTSWITCH_ENABLED = True
FEATURE_MAGIC_MASK_ENABLED = True
FEATURE_VOICE_PROCESSOR_ENABLED = True
FEATURE_ONE_CLICK_VIDEO_ENABLED = True


# =============================================================================
# VALIDATION HELPER FUNCTIONS
# =============================================================================


def validate_constants() -> bool:
    """Validate all constants are properly configured"""
    issues = []

    # Check directory existence (create if needed)
    for dir_path in [UPLOAD_DIR, EXPORT_DIR, CACHE_DIR]:
        if not dir_path.exists():
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                issues.append(f"Cannot create directory {dir_path}: {e}")

    # Check JWT configuration in production
    if IS_PRODUCTION:
        jwt_secret = os.getenv("JWT_SECRET")
        if not jwt_secret or len(jwt_secret) < JWT_SECRET_MIN_LENGTH:
            issues.append("JWT_SECRET must be configured in production")

    # Check memory limits
    if MAX_MEMORY_MB < MEMORY_WARNING_THRESHOLD_MB:
        issues.append("MAX_MEMORY_MB must be greater than MEMORY_WARNING_THRESHOLD_MB")

    if issues:
        import logging

        logger = logging.getLogger(__name__)
        for issue in issues:
            logger.error(f"Configuration issue: {issue}")
        return False

    return True


@dataclass
class RuntimeConfig:
    """Runtime configuration (can be modified at runtime)"""

    debug_mode: bool = IS_DEVELOPMENT
    verbose_logging: bool = IS_DEVELOPMENT
    enable_profiling: bool = False
    enable_metrics: bool = METRICS_COLLECTION_ENABLED

    def to_dict(self):
        """Convert to dictionary"""
        return {
            "debug_mode": self.debug_mode,
            "verbose_logging": self.verbose_logging,
            "enable_profiling": self.enable_profiling,
            "enable_metrics": self.enable_metrics,
        }


# Global runtime config instance
runtime_config = RuntimeConfig()
