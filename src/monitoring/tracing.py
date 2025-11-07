"""
Distributed Tracing - OpenTelemetry Integration

Provides request tracing for:
- HTTP request flows
- Database operations
- External API calls
- Background tasks
- Video processing pipeline

Usage:
    from src.monitoring.tracing import trace_request, trace_db_query

    @trace_request("POST", "/api/upload")
    async def upload_endpoint(...):
        ...

    with trace_db_query("SELECT", "projects"):
        db.execute("SELECT * FROM projects")
"""

import functools
import logging
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Try to import OpenTelemetry
try:
    from opentelemetry import trace
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.trace import Status, StatusCode

    OPENTELEMETRY_AVAILABLE = True
except ImportError:
    OPENTELEMETRY_AVAILABLE = False
    trace = None
    Status = None
    StatusCode = None


class TracingManager:
    """
    Distributed tracing manager using OpenTelemetry

    Provides request tracing, span creation, and context propagation
    """

    def __init__(self, service_name: str = "autoresolve", enabled: bool = True):
        """
        Initialize tracing manager

        Args:
            service_name: Service name for traces
            enabled: Whether tracing is enabled
        """
        self.enabled = enabled and OPENTELEMETRY_AVAILABLE
        self.service_name = service_name

        if not self.enabled:
            logger.warning("OpenTelemetry not available - tracing disabled")
            self.tracer = None
            return

        # Initialize tracer provider
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        # Add console exporter for development
        if logger.level == logging.DEBUG:
            console_exporter = ConsoleSpanExporter()
            provider.add_span_processor(BatchSpanProcessor(console_exporter))

        trace.set_tracer_provider(provider)
        self.tracer = trace.get_tracer(__name__)

        logger.info(f"✓ Tracing initialized for service: {service_name}")

    @contextmanager
    def span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """
        Create a tracing span

        Args:
            name: Span name
            attributes: Optional span attributes

        Usage:
            with tracing.span("database_query", {"table": "projects"}):
                db.execute("SELECT * FROM projects")
        """
        if not self.enabled or not self.tracer:
            yield
            return

        with self.tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, str(value))
            try:
                yield span
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
                raise

    def trace_function(
        self, name: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None
    ):
        """
        Decorator to trace a function

        Args:
            name: Span name (defaults to function name)
            attributes: Optional span attributes

        Usage:
            @tracing.trace_function("process_video", {"video_id": "123"})
            def process_video(video_id: str):
                ...
        """

        def decorator(func: Callable) -> Callable:
            span_name = name or func.__name__

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                if not self.enabled or not self.tracer:
                    return func(*args, **kwargs)

                with self.span(span_name, attributes):
                    return func(*args, **kwargs)

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                if not self.enabled or not self.tracer:
                    return await func(*args, **kwargs)

                with self.span(span_name, attributes):
                    return await func(*args, **kwargs)

            if hasattr(func, "__code__") and func.__code__.co_flags & 0x80:  # CO_COROUTINE
                return async_wrapper
            return sync_wrapper

        return decorator


# Global tracing instance
_tracing_instance: Optional[TracingManager] = None


def get_tracing() -> TracingManager:
    """Get global tracing manager instance"""
    global _tracing_instance
    if _tracing_instance is None:
        _tracing_instance = TracingManager()
    return _tracing_instance


def trace_request(method: str, endpoint: str):
    """
    Decorator to trace HTTP requests

    Args:
        method: HTTP method
        endpoint: Endpoint path

    Usage:
        @trace_request("POST", "/api/upload")
        async def upload_endpoint(...):
            ...
    """
    tracing = get_tracing()

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            with tracing.span(
                f"{method} {endpoint}", {"http.method": method, "http.route": endpoint}
            ):
                return await func(*args, **kwargs)

        return wrapper

    return decorator


def trace_db_query(operation: str, table: str):
    """
    Context manager to trace database queries

    Args:
        operation: Operation type (SELECT, INSERT, etc.)
        table: Table name

    Usage:
        with trace_db_query("SELECT", "projects"):
            db.execute("SELECT * FROM projects")
    """
    tracing = get_tracing()
    return tracing.span(f"db.{operation.lower()}", {"db.operation": operation, "db.table": table})


def trace_external_api(service: str, endpoint: str):
    """
    Context manager to trace external API calls

    Args:
        service: Service name (e.g., "resolve_api")
        endpoint: API endpoint

    Usage:
        with trace_external_api("resolve_api", "GetCurrentProject"):
            resolve_api.get_current_project()
    """
    tracing = get_tracing()
    return tracing.span(
        f"external.{service}", {"external.service": service, "external.endpoint": endpoint}
    )
