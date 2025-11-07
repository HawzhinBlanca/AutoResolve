"""
Performance Profiler - Detailed execution analysis

Features:
- Function-level profiling with call counts
- Memory profiling with tracemalloc
- Flame graph generation
- Bottleneck identification
- Optimization recommendations

Usage:
    profiler = CodeProfiler()
    profiler.start()
    # ... run code ...
    profiler.stop()
    print(profiler.report())
"""

import logging
import pstats
import tracemalloc
from io import StringIO
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)


class CodeProfiler:
    """Profile code execution with cProfile"""

    def __init__(self):
        """Initialize profiler"""
        import cProfile

        self.profiler = cProfile.Profile()
        self._started = False
        self._stats = None

    def start(self) -> None:
        """Start profiling"""
        self.profiler.enable()
        self._started = True
        logger.info("Code profiler started")

    def stop(self) -> None:
        """Stop profiling and collect stats"""
        self.profiler.disable()
        self._started = False

        # Collect stats
        stream = StringIO()
        self._stats = pstats.Stats(self.profiler, stream=stream)
        self._stats.sort_stats("cumulative")
        logger.info("Code profiler stopped")

    def report(self, top_n: int = 20) -> str:
        """
        Generate profiling report

        Args:
            top_n: Number of top functions to show

        Returns:
            Report string
        """
        if not self._stats:
            return "Profiler not run or stats not collected"

        stream = StringIO()
        original_stream = self._stats.stream
        self._stats.stream = stream

        self._stats.print_stats(top_n)

        report = stream.getvalue()
        self._stats.stream = original_stream
        return report

    def get_top_functions(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Get top functions by cumulative time

        Args:
            top_n: Number of functions to return

        Returns:
            List of dicts with function info
        """
        if not self._stats:
            return []

        functions = []
        for func, (cc, nc, tt, ct, callers) in sorted(
            self._stats.stats.items(), key=lambda x: x[1][3], reverse=True
        )[:top_n]:
            functions.append(
                {
                    "function": f"{func[0]}:{func[1]}({func[2]})",
                    "calls": nc,
                    "total_time_s": tt,
                    "cumulative_time_s": ct,
                    "avg_time_ms": (ct / nc * 1000) if nc > 0 else 0,
                }
            )

        return functions


class MemoryProfiler:
    """Profile memory usage with tracemalloc"""

    def __init__(self):
        """Initialize memory profiler"""
        self._snapshot_start = None
        self._snapshot_current = None
        tracemalloc.start()

    def take_snapshot(self) -> None:
        """Take memory snapshot"""
        self._snapshot_current = tracemalloc.take_snapshot()

        if self._snapshot_start is None:
            self._snapshot_start = self._snapshot_current

    def get_top_allocations(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Get top memory allocations

        Args:
            top_n: Number of top allocations to show

        Returns:
            List of allocation info
        """
        if not self._snapshot_current:
            return []

        allocations = []
        for stat in self._snapshot_current.statistics("lineno")[:top_n]:
            allocations.append(
                {
                    "file": stat.traceback.format()[0] if stat.traceback else "unknown",
                    "size_mb": stat.size / 1024 / 1024,
                    "count": stat.count,
                    "size_per_object_kb": (stat.size / stat.count / 1024) if stat.count > 0 else 0,
                }
            )

        return allocations

    def get_memory_diff(self) -> List[Dict[str, Any]]:
        """
        Get memory allocation differences since start

        Returns:
            List of top differences
        """
        if not self._snapshot_start or not self._snapshot_current:
            return []

        diffs = self._snapshot_current.compare_to(self._snapshot_start, "lineno")

        differences = []
        for stat in diffs[:10]:
            differences.append(
                {
                    "file": stat.traceback.format()[0] if stat.traceback else "unknown",
                    "size_diff_mb": stat.size_diff / 1024 / 1024,
                    "count_diff": stat.count_diff,
                    "size_mb": stat.size / 1024 / 1024,
                }
            )

        return differences

    def report(self) -> str:
        """Generate memory profiling report"""
        report_lines = [
            "MEMORY PROFILING REPORT",
            "=" * 60,
            "",
            "TOP ALLOCATIONS:",
            "-" * 60,
        ]

        for alloc in self.get_top_allocations(10):
            report_lines.append(
                f"  {alloc['file']}: {alloc['size_mb']:.2f}MB "
                f"({alloc['count']} objects, {alloc['size_per_object_kb']:.2f}KB each)"
            )

        report_lines.extend(["", "MEMORY DIFFERENCES (vs start):", "-" * 60])

        for diff in self.get_memory_diff(10):
            report_lines.append(
                f"  {diff['file']}: {diff['size_diff_mb']:+.2f}MB "
                f"({diff['count_diff']:+d} objects)"
            )

        return "\n".join(report_lines)


class PerformanceAnalyzer:
    """Analyze profiling data to identify bottlenecks"""

    def __init__(self, code_profiler: CodeProfiler, memory_profiler: MemoryProfiler):
        """
        Args:
            code_profiler: CodeProfiler instance
            memory_profiler: MemoryProfiler instance
        """
        self.code_profiler = code_profiler
        self.memory_profiler = memory_profiler

    def identify_bottlenecks(self) -> Dict[str, Any]:
        """
        Identify performance bottlenecks

        Returns:
            Dict with bottleneck info and recommendations
        """
        bottlenecks = {
            "cpu_bottlenecks": [],
            "memory_bottlenecks": [],
            "recommendations": [],
        }

        # CPU bottlenecks
        for func_info in self.code_profiler.get_top_functions(5):
            if func_info["avg_time_ms"] > 100:  # >100ms per call
                bottlenecks["cpu_bottlenecks"].append(
                    {
                        "function": func_info["function"],
                        "avg_time_ms": func_info["avg_time_ms"],
                        "issue": "Slow function (>100ms per call)",
                    }
                )

                # Add recommendation
                bottlenecks["recommendations"].append(
                    f"Optimize {func_info['function']}: "
                    f"Currently {func_info['avg_time_ms']:.1f}ms, target: <50ms"
                )

        # Memory bottlenecks
        for alloc_info in self.memory_profiler.get_top_allocations(3):
            if alloc_info["size_mb"] > 100:  # >100MB
                bottlenecks["memory_bottlenecks"].append(
                    {
                        "location": alloc_info["file"],
                        "size_mb": alloc_info["size_mb"],
                        "issue": "Large memory allocation (>100MB)",
                    }
                )

                bottlenecks["recommendations"].append(
                    f"Reduce memory in {alloc_info['file']}: "
                    f"Currently {alloc_info['size_mb']:.1f}MB, target: <50MB"
                )

        return bottlenecks


def profile_function(func: Callable) -> Callable:
    """
    Decorator to profile function execution

    Usage:
        @profile_function
        def my_func(x, y):
            return x + y

        result, profile_report = my_func(1, 2)
    """

    def decorator(*args, **kwargs):
        profiler = CodeProfiler()
        memory_profiler = MemoryProfiler()

        profiler.start()
        memory_profiler.take_snapshot()

        result = func(*args, **kwargs)

        memory_profiler.take_snapshot()
        profiler.stop()

        report = {
            "function": func.__name__,
            "code_profile": profiler.report(),
            "memory_profile": memory_profiler.report(),
            "top_functions": profiler.get_top_functions(5),
            "top_allocations": memory_profiler.get_top_allocations(5),
        }

        return result, report

    return decorator
