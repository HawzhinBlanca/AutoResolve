"""
Memory Tracking and Reporting System

Tracks:
- RSS (Resident Set Size) - actual memory used
- Peak memory usage
- Memory per component
- Memory trends over time
- Memory warnings and alerts

Integration points:
- V-JEPA embedder initialization
- Director analysis execution
- B-roll selection processing
- Timeline generation
"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import psutil

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    """Single memory measurement"""

    timestamp: float
    rss_mb: float
    peak_mb: float
    available_mb: float
    component: str
    operation: str


class MemoryTracker:
    """Track memory usage across components"""

    def __init__(self, warning_threshold_mb: int = 13000, error_threshold_mb: int = 15000):
        """
        Args:
            warning_threshold_mb: Warning if exceeds this (default 13GB)
            error_threshold_mb: Error if exceeds this (default 15GB)
        """
        self.warning_threshold = warning_threshold_mb
        self.error_threshold = error_threshold_mb
        self._process = psutil.Process()
        self._snapshots: List[MemorySnapshot] = []
        self._peak_memory = 0
        self._component_stats: Dict[str, Dict] = {}
        self._start_memory = self._get_rss()

    def _get_rss(self) -> float:
        """Get current RSS in MB"""
        try:
            return self._process.memory_info().rss / 1024 / 1024
        except:
            return 0

    def _get_peak(self) -> float:
        """Get peak RSS in MB"""
        try:
            # This is an approximation; actual peak tracking requires OS-level monitoring
            if self._snapshots:
                return max(s.peak_mb for s in self._snapshots)
            return self._get_rss()
        except:
            return 0

    def _get_available(self) -> float:
        """Get available system memory in MB"""
        try:
            return psutil.virtual_memory().available / 1024 / 1024
        except:
            return 0

    def start_tracking(self, component: str, operation: str) -> None:
        """
        Start tracking memory for an operation

        Args:
            component: Component name (e.g., 'vjepa_embedder')
            operation: Operation name (e.g., 'embed_video')
        """
        rss = self._get_rss()
        self._peak_memory = max(self._peak_memory, rss)

        snapshot = MemorySnapshot(
            timestamp=time.time(),
            rss_mb=rss,
            peak_mb=self._peak_memory,
            available_mb=self._get_available(),
            component=component,
            operation=operation,
        )
        self._snapshots.append(snapshot)

        # Check thresholds
        if rss > self.error_threshold:
            logger.error(
                f"CRITICAL: Memory usage {rss:.0f}MB exceeds error threshold {self.error_threshold}MB"
            )
        elif rss > self.warning_threshold:
            logger.warning(
                f"WARNING: Memory usage {rss:.0f}MB exceeds warning threshold {self.warning_threshold}MB"
            )
        else:
            logger.info(
                f"[{component}] {operation}: {rss:.0f}MB ({rss - self._start_memory:+.0f}MB from start)"
            )

        # Track per-component
        if component not in self._component_stats:
            self._component_stats[component] = {
                "count": 0,
                "total_mb": 0,
                "peak_mb": 0,
                "avg_mb": 0,
            }

        stats = self._component_stats[component]
        stats["count"] += 1
        stats["total_mb"] += rss
        stats["peak_mb"] = max(stats["peak_mb"], rss)
        stats["avg_mb"] = stats["total_mb"] / stats["count"]

    def end_tracking(self, component: str) -> None:
        """
        End tracking for component

        Args:
            component: Component name
        """
        rss = self._get_rss()
        logger.info(f"[{component}] Operation complete: {rss:.0f}MB")

    def get_memory_report(self) -> str:
        """
        Generate memory report

        Returns:
            Formatted memory report
        """
        lines = [
            "=" * 70,
            "MEMORY USAGE REPORT",
            "=" * 70,
            "",
            f"Current RSS:    {self._get_rss():.0f}MB",
            f"Peak RSS:       {self._peak_memory:.0f}MB",
            f"Available:      {self._get_available():.0f}MB",
            f"Start Memory:   {self._start_memory:.0f}MB",
            f"Increase:       {self._get_rss() - self._start_memory:+.0f}MB",
            "",
            "COMPONENT BREAKDOWN:",
            "-" * 70,
        ]

        for component, stats in sorted(
            self._component_stats.items(), key=lambda x: x[1]["peak_mb"], reverse=True
        ):
            lines.append(
                f"  {component:30s} Peak: {stats['peak_mb']:7.0f}MB "
                f"Avg: {stats['avg_mb']:7.0f}MB ({stats['count']:3d} ops)"
            )

        lines.extend(
            [
                "",
                "MEMORY TIMELINE (Last 10 snapshots):",
                "-" * 70,
            ]
        )

        for snapshot in self._snapshots[-10:]:
            lines.append(
                f"  {snapshot.component:20s} {snapshot.operation:20s} "
                f"{snapshot.rss_mb:7.0f}MB ({snapshot.rss_mb - self._start_memory:+6.0f}MB)"
            )

        return "\n".join(lines)

    def get_component_stats(self, component: str) -> Optional[Dict]:
        """
        Get stats for specific component

        Args:
            component: Component name

        Returns:
            Stats dict or None
        """
        return self._component_stats.get(component)

    def get_all_stats(self) -> Dict[str, Dict]:
        """Get all component stats"""
        return self._component_stats


class MemoryBudgetManager:
    """Manage memory budgets for components"""

    def __init__(self, total_budget_mb: int = 16000, reserve_mb: int = 1000):
        """
        Args:
            total_budget_mb: Total memory budget
            reserve_mb: System reserve to never use
        """
        self.total_budget = total_budget_mb
        self.reserve = reserve_mb
        self.available_budget = total_budget_mb - reserve_mb
        self._allocations: Dict[str, int] = {}

    def allocate(self, component: str, budget_mb: int) -> bool:
        """
        Allocate memory budget to component

        Args:
            component: Component name
            budget_mb: Memory budget in MB

        Returns:
            True if allocation successful
        """
        total_allocated = sum(self._allocations.values())

        if total_allocated + budget_mb > self.available_budget:
            logger.error(
                f"Cannot allocate {budget_mb}MB to {component}: "
                f"only {self.available_budget - total_allocated}MB available"
            )
            return False

        self._allocations[component] = budget_mb
        logger.info(f"Allocated {budget_mb}MB to {component}")
        return True

    def get_budget(self, component: str) -> Optional[int]:
        """Get allocated budget for component"""
        return self._allocations.get(component)

    def get_remaining(self) -> int:
        """Get remaining unallocated budget"""
        return self.available_budget - sum(self._allocations.values())

    def get_budget_report(self) -> str:
        """Generate budget report"""
        lines = [
            "=" * 70,
            "MEMORY BUDGET REPORT",
            "=" * 70,
            f"Total Budget:      {self.total_budget}MB",
            f"System Reserve:    {self.reserve}MB",
            f"Available Budget:  {self.available_budget}MB",
            f"Allocated:         {sum(self._allocations.values())}MB",
            f"Remaining:         {self.get_remaining()}MB",
            "",
            "COMPONENT ALLOCATIONS:",
            "-" * 70,
        ]

        for component, budget in sorted(
            self._allocations.items(), key=lambda x: x[1], reverse=True
        ):
            pct = (budget / self.available_budget) * 100
            lines.append(f"  {component:30s} {budget:6}MB ({pct:5.1f}%)")

        return "\n".join(lines)


class MemoryAlertSystem:
    """Alert on memory issues"""

    def __init__(self, tracker: MemoryTracker):
        """
        Args:
            tracker: MemoryTracker instance
        """
        self.tracker = tracker
        self._alerts: List[str] = []

    def check_memory_health(self) -> Dict[str, any]:
        """
        Check overall memory health

        Returns:
            Dict with health status and alerts
        """
        rss = self.tracker._get_rss()
        peak = self.tracker._peak_memory
        available = self.tracker._get_available()

        health = {
            "status": "HEALTHY",
            "alerts": [],
            "warnings": [],
        }

        # Check thresholds
        if rss > self.tracker.error_threshold:
            health["status"] = "CRITICAL"
            health["alerts"].append(
                f"Memory usage {rss:.0f}MB exceeds error threshold {self.tracker.error_threshold}MB"
            )
        elif rss > self.tracker.warning_threshold:
            health["status"] = "WARNING"
            health["warnings"].append(
                f"Memory usage {rss:.0f}MB exceeds warning threshold {self.tracker.warning_threshold}MB"
            )

        # Check available memory
        if available < 1000:  # <1GB available
            health["status"] = "WARNING"
            health["warnings"].append(f"Low available memory: {available:.0f}MB")

        # Check growth rate
        if peak > rss * 1.3:  # 30% variance between current and peak
            health["warnings"].append(
                f"High memory variance: peak {peak:.0f}MB vs current {rss:.0f}MB"
            )

        return health


# Global memory tracker instance
_memory_tracker: Optional[MemoryTracker] = None


def get_memory_tracker() -> MemoryTracker:
    """Get or create global memory tracker"""
    global _memory_tracker

    if _memory_tracker is None:
        _memory_tracker = MemoryTracker()

    return _memory_tracker
