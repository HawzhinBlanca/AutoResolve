"""Backend module public API with lazy exports."""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

__all__ = [
    # Reliability
    "ThreadSafeWebSocketManager",
    "LRUTaskManager",
    "AsyncExceptionHandler",
    "BackgroundTaskScheduler",
    "TaskInfo",
    "get_websocket_manager",
    "get_task_manager",
    "get_background_scheduler",
    
    # Performance
    "TimelineOptimizer",
    "RMSCalculator",
    "MemoryOptimizer",
    "BatchProcessor",
    "get_timeline_optimizer",
    "get_rms_calculator",
    "get_memory_optimizer",
    
    # Constants (key ones)
    "ENVIRONMENT",
    "IS_PRODUCTION",
    "BASE_DIR",
    "UPLOAD_DIR",
    "MAX_UPLOAD_SIZE",
    "API_VERSION",
    "runtime_config",
    
    # Errors
    "AutoResolveException",
    "ValidationError",
    "NotFoundError",
    "ProcessingError",
    "ErrorHandler",
    "ErrorResponse",
    "error_handler",
]


_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Reliability
    "ThreadSafeWebSocketManager": (".reliability", "ThreadSafeWebSocketManager"),
    "LRUTaskManager": (".reliability", "LRUTaskManager"),
    "AsyncExceptionHandler": (".reliability", "AsyncExceptionHandler"),
    "BackgroundTaskScheduler": (".reliability", "BackgroundTaskScheduler"),
    "TaskInfo": (".reliability", "TaskInfo"),
    "get_websocket_manager": (".reliability", "get_websocket_manager"),
    "get_task_manager": (".reliability", "get_task_manager"),
    "get_background_scheduler": (".reliability", "get_background_scheduler"),
    # Performance
    "TimelineOptimizer": (".performance", "TimelineOptimizer"),
    "RMSCalculator": (".performance", "RMSCalculator"),
    "MemoryOptimizer": (".performance", "MemoryOptimizer"),
    "BatchProcessor": (".performance", "BatchProcessor"),
    "get_timeline_optimizer": (".performance", "get_timeline_optimizer"),
    "get_rms_calculator": (".performance", "get_rms_calculator"),
    "get_memory_optimizer": (".performance", "get_memory_optimizer"),
    # Constants
    "ENVIRONMENT": (".constants", "ENVIRONMENT"),
    "IS_PRODUCTION": (".constants", "IS_PRODUCTION"),
    "IS_DEVELOPMENT": (".constants", "IS_DEVELOPMENT"),
    "BASE_DIR": (".constants", "BASE_DIR"),
    "UPLOAD_DIR": (".constants", "UPLOAD_DIR"),
    "EXPORT_DIR": (".constants", "EXPORT_DIR"),
    "CACHE_DIR": (".constants", "CACHE_DIR"),
    "TEMP_DIR": (".constants", "TEMP_DIR"),
    "STATIC_DIR": (".constants", "STATIC_DIR"),
    "MAX_FIELD_SIZE": (".constants", "MAX_FIELD_SIZE"),
    "MAX_REQUEST_SIZE": (".constants", "MAX_REQUEST_SIZE"),
    "MAX_UPLOAD_SIZE": (".constants", "MAX_UPLOAD_SIZE"),
    "JWT_ACCESS_TOKEN_TTL": (".constants", "JWT_ACCESS_TOKEN_TTL"),
    "JWT_REFRESH_TOKEN_TTL": (".constants", "JWT_REFRESH_TOKEN_TTL"),
    "MAX_CONCURRENT_TASKS": (".constants", "MAX_CONCURRENT_TASKS"),
    "MAX_TASKS_IN_MEMORY": (".constants", "MAX_TASKS_IN_MEMORY"),
    "TASK_TTL_SECONDS": (".constants", "TASK_TTL_SECONDS"),
    "AUDIO_SAMPLE_RATE": (".constants", "AUDIO_SAMPLE_RATE"),
    "AUDIO_FRAME_LENGTH": (".constants", "AUDIO_FRAME_LENGTH"),
    "SILENCE_THRESHOLD_DB": (".constants", "SILENCE_THRESHOLD_DB"),
    "VIDEO_FPS_DEFAULT": (".constants", "VIDEO_FPS_DEFAULT"),
    "DEFAULT_CLIP_DURATION_SECONDS": (".constants", "DEFAULT_CLIP_DURATION_SECONDS"),
    "MIN_GAP_DURATION_SECONDS": (".constants", "MIN_GAP_DURATION_SECONDS"),
    "TRACK_VIDEO_PRIMARY": (".constants", "TRACK_VIDEO_PRIMARY"),
    "TRACK_VIDEO_BROLL": (".constants", "TRACK_VIDEO_BROLL"),
    "API_VERSION": (".constants", "API_VERSION"),
    "HTTP_OK": (".constants", "HTTP_OK"),
    "HTTP_BAD_REQUEST": (".constants", "HTTP_BAD_REQUEST"),
    "HTTP_UNAUTHORIZED": (".constants", "HTTP_UNAUTHORIZED"),
    "HTTP_NOT_FOUND": (".constants", "HTTP_NOT_FOUND"),
    "HTTP_INTERNAL_ERROR": (".constants", "HTTP_INTERNAL_ERROR"),
    "runtime_config": (".constants", "runtime_config"),
    "validate_constants": (".constants", "validate_constants"),
    # Errors
    "AutoResolveException": (".errors", "AutoResolveException"),
    "ValidationError": (".errors", "ValidationError"),
    "AuthenticationError": (".errors", "AuthenticationError"),
    "AuthorizationError": (".errors", "AuthorizationError"),
    "NotFoundError": (".errors", "NotFoundError"),
    "ConflictError": (".errors", "ConflictError"),
    "RateLimitError": (".errors", "RateLimitError"),
    "ProcessingError": (".errors", "ProcessingError"),
    "ExternalServiceError": (".errors", "ExternalServiceError"),
    "TimeoutError": (".errors", "TimeoutError"),
    "ResourceExhaustedError": (".errors", "ResourceExhaustedError"),
    "ErrorHandler": (".errors", "ErrorHandler"),
    "ErrorResponse": (".errors", "ErrorResponse"),
    "ErrorCategory": (".errors", "ErrorCategory"),
    "error_handler": (".errors", "error_handler"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(name)

    module_name, attribute = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value
