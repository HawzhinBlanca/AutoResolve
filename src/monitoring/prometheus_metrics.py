"""
Prometheus Metrics - Production Observability

Provides comprehensive metrics for monitoring:
- Request rates and latencies
- Error rates by endpoint
- Database query performance
- Circuit breaker states
- Resource usage (memory, CPU)
- Business metrics (videos processed, etc.)

Usage:
    from src.monitoring.prometheus_metrics import metrics

    metrics.record_request_duration("POST", "/api/upload", 0.5)
    metrics.record_error("POST", "/api/upload", "validation_error")
"""

import time
from typing import Dict, Optional

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest

try:
    from prometheus_client import REGISTRY
except ImportError:
    # Fallback if prometheus_client not available
    REGISTRY = None


class PrometheusMetrics:
    """
    Prometheus metrics collector for AutoResolve

    Metrics collected:
    - HTTP request rates and latencies
    - Error rates by endpoint and type
    - Database query performance
    - Circuit breaker states
    - Resource usage
    - Business metrics
    """

    def __init__(self):
        """Initialize Prometheus metrics"""
        if REGISTRY is None:
            self.enabled = False
            return

        self.enabled = True

        # HTTP Request Metrics
        self.http_requests_total = Counter(
            "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status_code"]
        )

        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "HTTP request duration in seconds",
            ["method", "endpoint"],
            buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0],
        )

        # Error Metrics
        self.http_errors_total = Counter(
            "http_errors_total", "Total HTTP errors", ["method", "endpoint", "error_type"]
        )

        # Database Metrics
        self.db_queries_total = Counter(
            "db_queries_total", "Total database queries", ["operation", "table"]
        )

        self.db_query_duration_seconds = Histogram(
            "db_query_duration_seconds",
            "Database query duration in seconds",
            ["operation", "table"],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
        )

        self.db_connection_pool_size = Gauge(
            "db_connection_pool_size",
            "Database connection pool size",
            ["state"],  # 'active', 'idle', 'total'
        )

        # Circuit Breaker Metrics
        self.circuit_breaker_state = Gauge(
            "circuit_breaker_state",
            "Circuit breaker state (0=closed, 1=open, 2=half_open)",
            ["service"],
        )

        self.circuit_breaker_failures = Counter(
            "circuit_breaker_failures_total", "Total circuit breaker failures", ["service"]
        )

        # Resource Metrics
        self.memory_usage_bytes = Gauge(
            "memory_usage_bytes", "Memory usage in bytes", ["type"]  # 'rss', 'vms', 'shared'
        )

        self.cpu_usage_percent = Gauge("cpu_usage_percent", "CPU usage percentage")

        # Business Metrics
        self.videos_processed_total = Counter(
            "videos_processed_total", "Total videos processed", ["status"]  # 'success', 'failed'
        )

        self.processing_duration_seconds = Histogram(
            "processing_duration_seconds",
            "Video processing duration in seconds",
            ["stage"],  # 'upload', 'analysis', 'export'
            buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 600.0],
        )

        # Application Info
        self.app_info = Info("app_info", "Application information")
        self.app_info.info({"version": "3.2.0", "name": "AutoResolve"})

    def record_request(self, method: str, endpoint: str, status_code: int, duration: float):
        """
        Record HTTP request metrics

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: Endpoint path
            status_code: HTTP status code
            duration: Request duration in seconds
        """
        if not self.enabled:
            return

        self.http_requests_total.labels(
            method=method, endpoint=endpoint, status_code=str(status_code)
        ).inc()

        self.http_request_duration_seconds.labels(method=method, endpoint=endpoint).observe(
            duration
        )

    def record_error(self, method: str, endpoint: str, error_type: str):
        """
        Record HTTP error

        Args:
            method: HTTP method
            endpoint: Endpoint path
            error_type: Error type (e.g., 'validation_error', 'server_error')
        """
        if not self.enabled:
            return

        self.http_errors_total.labels(method=method, endpoint=endpoint, error_type=error_type).inc()

    def record_db_query(self, operation: str, table: str, duration: float):
        """
        Record database query metrics

        Args:
            operation: Operation type (SELECT, INSERT, UPDATE, DELETE)
            table: Table name
            duration: Query duration in seconds
        """
        if not self.enabled:
            return

        self.db_queries_total.labels(operation=operation, table=table).inc()

        self.db_query_duration_seconds.labels(operation=operation, table=table).observe(duration)

    def record_circuit_breaker_state(self, service: str, state: str):
        """
        Record circuit breaker state

        Args:
            service: Service name (e.g., 'database', 'resolve_api')
            state: State ('closed', 'open', 'half_open')
        """
        if not self.enabled:
            return

        state_value = {"closed": 0, "open": 1, "half_open": 2}.get(state, 0)
        self.circuit_breaker_state.labels(service=service).set(state_value)

    def record_circuit_breaker_failure(self, service: str):
        """
        Record circuit breaker failure

        Args:
            service: Service name
        """
        if not self.enabled:
            return

        self.circuit_breaker_failures.labels(service=service).inc()

    def record_memory_usage(self, rss_bytes: int, vms_bytes: Optional[int] = None):
        """
        Record memory usage

        Args:
            rss_bytes: Resident Set Size in bytes
            vms_bytes: Virtual Memory Size in bytes (optional)
        """
        if not self.enabled:
            return

        self.memory_usage_bytes.labels(type="rss").set(rss_bytes)
        if vms_bytes is not None:
            self.memory_usage_bytes.labels(type="vms").set(vms_bytes)

    def record_cpu_usage(self, percent: float):
        """
        Record CPU usage

        Args:
            percent: CPU usage percentage (0-100)
        """
        if not self.enabled:
            return

        self.cpu_usage_percent.set(percent)

    def record_video_processed(
        self, status: str, duration: Optional[float] = None, stage: Optional[str] = None
    ):
        """
        Record video processing metrics

        Args:
            status: Processing status ('success' or 'failed')
            duration: Processing duration in seconds (optional)
            stage: Processing stage (optional)
        """
        if not self.enabled:
            return

        self.videos_processed_total.labels(status=status).inc()

        if duration is not None and stage is not None:
            self.processing_duration_seconds.labels(stage=stage).observe(duration)

    def update_db_pool_size(self, active: int, idle: int, total: int):
        """
        Update database connection pool size metrics

        Args:
            active: Number of active connections
            idle: Number of idle connections
            total: Total connections
        """
        if not self.enabled:
            return

        self.db_connection_pool_size.labels(state="active").set(active)
        self.db_connection_pool_size.labels(state="idle").set(idle)
        self.db_connection_pool_size.labels(state="total").set(total)


# Global metrics instance
_metrics_instance: Optional[PrometheusMetrics] = None


def get_metrics() -> PrometheusMetrics:
    """Get global Prometheus metrics instance"""
    global _metrics_instance
    if _metrics_instance is None:
        _metrics_instance = PrometheusMetrics()
    return _metrics_instance


def get_metrics_endpoint():
    """
    Get Prometheus metrics endpoint handler

    Returns:
        FastAPI response with metrics in Prometheus format
    """
    from fastapi.responses import Response

    if not get_metrics().enabled:
        return Response(
            content="Prometheus metrics not available", status_code=503, media_type="text/plain"
        )

    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
