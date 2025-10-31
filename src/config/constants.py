"""
Global constants for AutoResolve.
Centralized configuration values to avoid magic numbers throughout the codebase.
"""

# ============================================================================
# Security Constants
# ============================================================================

# Maximum size limits for security scanning
MAX_FIELD_SIZE = 50 * 1024  # 50KB per field
MAX_REQUEST_SIZE = 500 * 1024  # 500KB total request size
MAX_FILENAME_LENGTH = 255  # Maximum filename length (filesystem limit)

# Rate limiting
RATE_LIMIT_PIPELINE_PER_MINUTE = 10  # Pipeline start requests per minute
RATE_LIMIT_LOGIN_PER_MINUTE = 5  # Login attempts per minute
RATE_LIMIT_DOWNLOAD_PER_MINUTE = 5  # Download requests per minute
RATE_LIMIT_BUCKET_CLEANUP_MINUTES = 1  # Clean buckets older than this

# Authentication
AUTH_BRUTE_FORCE_DELAY_SECONDS = 0.5  # Delay to slow down brute force attempts
AUTH_MIN_PASSWORD_LENGTH = 8  # Minimum password length
JWT_ACCESS_TOKEN_TTL_SECONDS = 3600  # 1 hour
JWT_REFRESH_TOKEN_TTL_SECONDS = 2592000  # 30 days
JWT_ALGORITHM = "HS256"  # JWT signing algorithm

# Security Patterns (for validation)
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

# ============================================================================
# Pipeline Processing Constants
# ============================================================================

# Pipeline stage weights (for progress tracking)
STAGE_WEIGHT_SILENCE_DETECTION = 0.3  # 30%
STAGE_WEIGHT_DIRECTOR_ANALYSIS = 0.3  # 30%
STAGE_WEIGHT_BROLL_SELECTION = 0.2  # 20%
STAGE_WEIGHT_TIMELINE_GENERATION = 0.1  # 10%
STAGE_WEIGHT_FINALIZATION = 0.1  # 10%

# Processing timeouts
PIPELINE_TASK_MAX_WAIT_SECONDS = 60  # Maximum wait time for task completion
FFMPEG_PROBE_TIMEOUT_SECONDS = 30  # FFprobe timeout
WEBSOCKET_RECEIVE_TIMEOUT_SECONDS = 60.0  # WebSocket message receive timeout

# ============================================================================
# WebSocket Constants
# ============================================================================

# WebSocket timing
WEBSOCKET_HEARTBEAT_INTERVAL_SECONDS = 1.5  # Guaranteed heartbeat frequency
WEBSOCKET_CHECK_INTERVAL_SECONDS = 0.1  # How often to check for updates

# WebSocket close codes
WS_CLOSE_CODE_UNAUTHORIZED = 4401  # Custom code for auth failure
WS_CLOSE_CODE_FORBIDDEN = 4403  # Custom code for forbidden origin

# ============================================================================
# Performance Constants
# ============================================================================

# Performance targets (SLA gates)
TARGET_REALTIME_FACTOR = 900  # Minimum 900x realtime processing
MINIMUM_REALTIME_FACTOR = 30  # Absolute minimum acceptable
TARGET_MEMORY_PEAK_GB = 16.0  # Maximum peak memory usage
TARGET_UI_MEMORY_MB = 200  # Maximum UI memory usage

# API response time targets (milliseconds)
TARGET_HEALTH_CHECK_MS = 50
TARGET_PIPELINE_START_MS = 100
TARGET_EXPORT_MS = 2000
TARGET_STATUS_QUERY_MS = 100
TARGET_WEBSOCKET_LATENCY_MS = 100

# ============================================================================
# Export Constants
# ============================================================================

# EDL export limits
MAX_EDL_CLIPS = 5000  # Maximum clips in EDL export
MAX_EDL_DURATION_HOURS = 6  # Maximum duration (in hours)
EDL_FRAMES_PER_SECOND_DEFAULT = 30  # Default FPS for EDL
EDL_FPS_MIN = 24  # Minimum FPS
EDL_FPS_MAX = 60  # Maximum FPS

# MP4 export defaults
MP4_DEFAULT_RESOLUTION = "1920x1080"
MP4_DEFAULT_FPS = 30
MP4_DEFAULT_CRF = 23  # Quality (lower = better, 0-51)
MP4_DEFAULT_PRESET = "medium"  # Encoding speed preset

# ============================================================================
# B-roll Selection Constants
# ============================================================================

# B-roll matching thresholds
BROLL_MIN_MATCH_RATE = 0.65  # Minimum score for B-roll match (65%)
BROLL_TOP_K_MATCHES = 3  # Number of top matches to consider
BROLL_MAX_TIMELINE_CLIPS = 5  # Maximum B-roll clips to add to timeline
BROLL_MAX_TEXT_QUERIES = 20  # Maximum text queries from transcript

# ============================================================================
# Silence Detection Constants
# ============================================================================

# Silence removal defaults (overridable by conf/ops.ini)
SILENCE_RMS_THRESH_DB = -34.0  # RMS threshold in dB
SILENCE_MIN_SILENCE_SECONDS = 0.35  # Minimum silence duration
SILENCE_MIN_KEEP_SECONDS = 0.40  # Minimum keep duration
SILENCE_PAD_SECONDS = 0.05  # Padding around speech segments

# Audio processing
AUDIO_HOP_LENGTH = 512  # Hop length for RMS calculation
AUDIO_FRAME_LENGTH = 2048  # Frame length for RMS calculation
AUDIO_RMS_EPSILON = 1e-10  # Small value to prevent log(0)

# ============================================================================
# Embedder Constants
# ============================================================================

# V-JEPA embedder
VJEPA_DEFAULT_FPS = 1.0  # Frames per second for extraction
VJEPA_DEFAULT_WINDOW = 16  # Window size for temporal segments
VJEPA_DEFAULT_MAX_SEGMENTS = 50  # Maximum segments to process
VJEPA_DEFAULT_STRATEGY = "temp_attn"  # Default embedding strategy

# CLIP embedder
CLIP_DEFAULT_BATCH_SIZE = 32  # Batch size for CLIP processing
CLIP_DEFAULT_MODEL = "ViT-B-32"  # Default CLIP model

# Embedder memory
EMBEDDER_MAX_RSS_GB = 14.0  # Maximum memory for embedders
EMBEDDER_WARMUP_GB = 8.0  # Warmup memory threshold

# ============================================================================
# Director Module Constants
# ============================================================================

# Scene analysis
DIRECTOR_DEFAULT_FPS = None  # Use video native FPS if None
DIRECTOR_DEFAULT_WINDOW = None  # Auto-calculate window size
DIRECTOR_VIDEO_DURATION_DEFAULT_SECONDS = 60.0  # Default if can't probe

# All director modules
DIRECTOR_MODULES = ["narrative", "emotion", "rhythm", "continuity", "emphasis"]

# ============================================================================
# File System Constants
# ============================================================================

# Directory paths (relative to base)
DEFAULT_ARTIFACTS_DIR = "artifacts"
DEFAULT_EXPORT_DIR = "exports"
DEFAULT_TEMP_DIR = "temp"
DEFAULT_LOGS_DIR = "logs"
DEFAULT_TIMELINE_DIR = "timelines"
DEFAULT_CACHE_DIR = "artifacts/cache"

# ============================================================================
# Planner Constants
# ============================================================================

# Feature extraction and weighting
PLANNER_NUM_FEATURES = 5  # Number of features in planning model
PLANNER_DEFAULT_WEIGHTS = [0.25, 0.2, 0.2, 0.2, 0.15]  # Default feature weights
PLANNER_WEIGHT_CLAMP_PERCENT = 0.1  # ±10% clamp range
PLANNER_FEEDBACK_WINDOW_WEEKS = 4  # Feedback aggregation window
PLANNER_WEIGHT_FILE = "planner_weights.json"  # Weights persistence file
PLANNER_FEEDBACK_FILE = "feedback.json"  # Feedback storage file

# ============================================================================
# HTTP and CORS Constants
# ============================================================================

# Default allowed origins for development
DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "file://",
]

# HTTP methods allowed
ALLOWED_HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

# HTTP headers allowed
ALLOWED_HTTP_HEADERS = ["Authorization", "Content-Type", "X-API-Key", "Accept"]

# ============================================================================
# Validation Constants
# ============================================================================

# Task ID validation
TASK_ID_PATTERN = r"[A-Za-z0-9._-]{1,64}"  # Regex pattern for valid task IDs
TASK_ID_MAX_LENGTH = 64

# ============================================================================
# Testing Constants
# ============================================================================

# Test configuration
TEST_SEED = 1234  # Random seed for reproducible tests
TEST_VIDEO_DURATION_MINUTES = 30  # Standard test video duration
TEST_BASE_URL = "http://localhost:8000"  # Default test backend URL

# ============================================================================
# Environment Defaults
# ============================================================================

# Backend configuration
DEFAULT_BACKEND_PORT = 8000
DEFAULT_BACKEND_VERSION = "3.2.0"
DEFAULT_LOG_LEVEL = "info"

# Python requirements
MIN_PYTHON_VERSION = (3, 12)  # Minimum required Python version
REQUIRED_FASTAPI_VERSION = "0.111.0"  # Required FastAPI version

# ============================================================================
# Monitoring and Telemetry Constants
# ============================================================================

# Metrics collection
TELEMETRY_MEMORY_PEAK_KEY = "memory_peak_mb"
TELEMETRY_PROCESSED_VIDEOS_KEY = "processed_videos"
TELEMETRY_TOTAL_PROCESSING_TIME_KEY = "total_processing_time"

# ============================================================================
# Security Patterns (for _pytector_scan)
# ============================================================================

# Command injection patterns
SECURITY_COMMAND_PATTERNS = [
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

# Path traversal patterns
SECURITY_PATH_PATTERNS = [
    "../../../",
    "..\\..\\..\\",
    "/etc/passwd",
    "/etc/shadow",
    "C:\\Windows\\System32",
]

# Script injection patterns
SECURITY_SCRIPT_PATTERNS = [
    "<script",
    "javascript:",
    "onload=",
    "onerror=",
    "eval(",
]
