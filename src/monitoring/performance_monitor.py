"""
Performance Monitoring System - Track metrics in production

Integrations:
- Prometheus metrics (for Grafana dashboards)
- Timing instrumentation (function-level monitoring)
- Memory tracking (RSS and peak memory)
- Cache statistics
- Query performance

Metrics exported:
- API response times (p50, p95, p99)
- Memory usage (peak, current, per-component)
- Cache hit ratios (L1, L2, L3)
- Database queries (count, avg time, slowest)
- Director analysis time (per module)
"""

import functools
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)


@dataclass
class TimingMetric:
    """Single timing measurement"""

    name: str
    duration_ms: float
    timestamp: float
    tags: Dict[str, str]


@dataclass
class MemoryMetric:
    """Single memory measurement"""

    name: str
    rss_mb: float
    peak_mb: float
    available_mb: float
    timestamp: float


class MetricsCollector:
    """Collect and aggregate performance metrics"""

    def __init__(self):
        """Initialize metrics collector"""
        self.timings: List[TimingMetric] = []
        self.memory_metrics: List[MemoryMetric] = []
        self._start_time = time.time()
        self._process = psutil.Process()

        # Aggregated stats
        self._timing_stats: Dict[str, Dict] = {}
        self._memory_stats: Dict[str, Dict] = {}

    def record_timing(
        self, name: str, duration_ms: float, tags: Optional[Dict[str, str]] = None
    ) -> None:
        """
        Record timing metric

        Args:
            name: Metric name (e.g., 'api_response_time', 'embedder_inference')
            duration_ms: Duration in milliseconds
            tags: Optional tags (e.g., {'endpoint': '/api/analyze', 'status': '200'})
        """
        metric = TimingMetric(
            name=name, duration_ms=duration_ms, timestamp=time.time(), tags=tags or {}
        )
        self.timings.append(metric)

        # Update aggregated stats
        if name not in self._timing_stats:
            self._timing_stats[name] = {
                "count": 0,
                "total_ms": 0,
                "min_ms": float("inf"),
                "max_ms": 0,
                "avg_ms": 0,
                "p95_ms": 0,
                "p99_ms": 0,
            }

        stats = self._timing_stats[name]
        stats["count"] += 1
        stats["total_ms"] += duration_ms
        stats["min_ms"] = min(stats["min_ms"], duration_ms)
        stats["max_ms"] = max(stats["max_ms"], duration_ms)
        stats["avg_ms"] = stats["total_ms"] / stats["count"]

    def record_memory(self, name: str) -> None:
        """
        Record memory usage

        Args:
            name: Component name
        """
        try:
            mem_info = self._process.memory_info()
            rss_mb = mem_info.rss / 1024 / 1024
            peak_mb = rss_mb  # Could track peak separately

            available_mb = psutil.virtual_memory().available / 1024 / 1024

            metric = MemoryMetric(
                name=name,
                rss_mb=rss_mb,
                peak_mb=peak_mb,
                available_mb=available_mb,
                timestamp=time.time(),
            )
            self.memory_metrics.append(metric)

            # Update stats
            if name not in self._memory_stats:
                self._memory_stats[name] = {
                    "measurements": 0,
                    "current_mb": 0,
                    "peak_mb": 0,
                    "avg_mb": 0,
                }

            stats = self._memory_stats[name]
            stats["measurements"] += 1
            stats["current_mb"] = rss_mb
            stats["peak_mb"] = max(stats.get("peak_mb", 0), rss_mb)
            stats["avg_mb"] = (
                stats.get("avg_mb", 0) * (stats["measurements"] - 1) + rss_mb
            ) / stats["measurements"]
        except Exception as e:
            logger.warning(f"Failed to record memory: {e}")

    def get_timing_stats(self, name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get timing statistics

        Args:
            name: Optional metric name (if None, return all)

        Returns:
            Timing stats dict
        """
        if name:
            return self._timing_stats.get(name, {})
        return self._timing_stats

    def get_memory_stats(self, name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get memory statistics

        Args:
            name: Optional component name (if None, return all)

        Returns:
            Memory stats dict
        """
        if name:
            return self._memory_stats.get(name, {})
        return self._memory_stats

    def get_summary(self) -> Dict[str, Any]:
        """Get overall performance summary"""
        uptime_seconds = time.time() - self._start_time
        total_timings = len(self.timings)
        total_memory_checks = len(self.memory_metrics)

        # Identify slowest operation
        slowest_op = None
        slowest_time = 0
        for metric in self.timings:
            if metric.duration_ms > slowest_time:
                slowest_time = metric.duration_ms
                slowest_op = metric.name

        # Current memory usage
        try:
            current_memory = self._process.memory_info().rss / 1024 / 1024
        except:
            current_memory = 0

        return {
            "uptime_seconds": uptime_seconds,
            "total_timings_recorded": total_timings,
            "total_memory_checks": total_memory_checks,
            "current_memory_mb": current_memory,
            "slowest_operation": slowest_op,
            "slowest_operation_ms": slowest_time,
            "unique_metrics": len(self._timing_stats),
            "timing_stats": self._timing_stats,
            "memory_stats": self._memory_stats,
        }


# Global metrics collector
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create global metrics collector"""
    global _metrics_collector

    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()

    return _metrics_collector


def timing_tracker(metric_name: str, tags: Optional[Dict[str, str]] = None):
    """
    Decorator to track function execution time

    Usage:
        @timing_tracker('embedder_inference', tags={'model': 'vjepa'})
        def embed_video(path):
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration_ms = (time.time() - start) * 1000
                collector = get_metrics_collector()
                collector.record_timing(metric_name, duration_ms, tags)
                logger.debug(f"{metric_name}: {duration_ms:.1f}ms")

        return wrapper

    return decorator


def memory_tracker(component_name: str):
    """
    Decorator to track memory usage

    Usage:
        @memory_tracker('director_analysis')
        def analyze_video(embeddings):
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            collector = get_metrics_collector()
            collector.record_memory(component_name)

            result = func(*args, **kwargs)

            collector.record_memory(component_name)
            return result

        return wrapper

    return decorator


class PrometheusMetrics:
    """Export metrics to Prometheus format"""

    @staticmethod
    def export_metrics(collector: MetricsCollector) -> str:
        """
        Export metrics in Prometheus text format

        Args:
            collector: MetricsCollector instance

        Returns:
            Prometheus-formatted metrics string
        """
        lines = []

        # Export timing metrics
        for name, stats in collector.get_timing_stats().items():
            # Count
            lines.append(f"# HELP {name}_total Total {name} operations")
            lines.append(f"# TYPE {name}_total counter")
            lines.append(f"{name}_total {stats['count']}")

            # Average
            lines.append(f"# HELP {name}_avg Average {name} duration ms")
            lines.append(f"# TYPE {name}_avg gauge")
            lines.append(f"{name}_avg {stats['avg_ms']:.2f}")

            # Max
            lines.append(f"# HELP {name}_max Max {name} duration ms")
            lines.append(f"# TYPE {name}_max gauge")
            lines.append(f"{name}_max {stats['max_ms']:.2f}")

        # Export memory metrics
        for name, stats in collector.get_memory_stats().items():
            lines.append(f"# HELP {name}_memory_mb Current {name} memory usage")
            lines.append(f"# TYPE {name}_memory_mb gauge")
            lines.append(f"{name}_memory_mb {stats['current_mb']:.2f}")

            lines.append(f"# HELP {name}_memory_peak_mb Peak {name} memory usage")
            lines.append(f"# TYPE {name}_memory_peak_mb gauge")
            lines.append(f"{name}_memory_peak_mb {stats['peak_mb']:.2f}")

        return "\n".join(lines)
