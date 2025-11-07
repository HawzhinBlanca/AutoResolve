#!/usr/bin/env python3
"""
Real-Time Performance Monitor
Monitor processing speed, memory usage, and other metrics during execution
"""

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import psutil


class PerformanceMonitor:
    """Monitor system and application performance in real-time"""

    def __init__(self, interval: float = 1.0, output_file: Optional[Path] = None):
        """
        Initialize monitor

        Args:
            interval: Sampling interval in seconds
            output_file: Optional file to log monitoring data
        """
        self.interval = interval
        self.output_file = output_file
        self.metrics = []
        self.running = False
        self.monitor_thread = None
        self.start_time = None
        self.process = psutil.Process(os.getpid())

        if output_file:
            output_file.parent.mkdir(parents=True, exist_ok=True)

    def start(self):
        """Start monitoring"""
        if self.running:
            return

        print("🔍 Starting performance monitor...")
        self.running = True
        self.start_time = time.time()

        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop(self) -> Dict:
        """Stop monitoring and return summary"""
        if not self.running:
            return {}

        print("⏹️  Stopping performance monitor...")
        self.running = False

        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)

        summary = self._generate_summary()

        if self.output_file:
            self._save_metrics()

        return summary

    def _monitor_loop(self):
        """Background monitoring loop"""
        try:
            while self.running:
                metric = self._collect_metric()
                self.metrics.append(metric)
                time.sleep(self.interval)
        except Exception as e:
            print(f"❌ Monitor error: {e}")

    def _collect_metric(self) -> Dict:
        """Collect a single performance metric"""
        try:
            # Memory metrics
            mem_info = self.process.memory_info()
            rss_mb = mem_info.rss / 1024 / 1024
            vms_mb = mem_info.vms / 1024 / 1024

            # CPU metrics
            cpu_percent = self.process.cpu_percent(interval=0.1)

            # System metrics
            system_mem = psutil.virtual_memory()
            system_memory_percent = system_mem.percent

            elapsed = time.time() - self.start_time if self.start_time else 0

            return {
                "timestamp": datetime.now().isoformat(),
                "elapsed_seconds": elapsed,
                "memory_rss_mb": rss_mb,
                "memory_vms_mb": vms_mb,
                "cpu_percent": cpu_percent,
                "system_memory_percent": system_memory_percent,
            }

        except Exception as e:
            return {"error": str(e)}

    def _generate_summary(self) -> Dict:
        """Generate summary statistics from collected metrics"""
        if not self.metrics:
            return {"error": "No metrics collected"}

        # Filter out error metrics
        valid_metrics = [m for m in self.metrics if "error" not in m]

        if not valid_metrics:
            return {"error": "No valid metrics"}

        # Memory statistics
        rss_values = [m["memory_rss_mb"] for m in valid_metrics]
        vms_values = [m["memory_vms_mb"] for m in valid_metrics]

        # CPU statistics
        cpu_values = [m["cpu_percent"] for m in valid_metrics if m["cpu_percent"] >= 0]

        total_duration = self.metrics[-1]["elapsed_seconds"] if self.metrics else 0

        summary = {
            "duration_seconds": total_duration,
            "sample_count": len(valid_metrics),
            "memory": {
                "rss_mb": {
                    "min": min(rss_values),
                    "max": max(rss_values),
                    "avg": sum(rss_values) / len(rss_values),
                    "peak_gb": max(rss_values) / 1024,
                },
                "vms_mb": {
                    "min": min(vms_values),
                    "max": max(vms_values),
                    "avg": sum(vms_values) / len(vms_values),
                },
            },
            "cpu": {
                "avg_percent": sum(cpu_values) / len(cpu_values) if cpu_values else 0,
                "max_percent": max(cpu_values) if cpu_values else 0,
                "min_percent": min(cpu_values) if cpu_values else 0,
            },
        }

        return summary

    def _save_metrics(self):
        """Save collected metrics to JSON file"""
        data = {
            "timestamp": datetime.now().isoformat(),
            "metrics": self.metrics,
            "summary": self._generate_summary(),
        }

        with open(self.output_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

        print(f"✅ Metrics saved to: {self.output_file}")

    def print_summary(self, summary: Optional[Dict] = None):
        """Print summary report"""
        if summary is None:
            summary = self._generate_summary()

        if "error" in summary:
            print(f"❌ {summary['error']}")
            return

        print("\n" + "=" * 70)
        print("📊 PERFORMANCE MONITORING SUMMARY")
        print("=" * 70 + "\n")

        print(f"Duration: {summary['duration_seconds']:.2f}s")
        print(f"Samples: {summary['sample_count']}")
        print()

        print("Memory Usage:")
        mem = summary["memory"]["rss_mb"]
        print(
            f"  RSS: {mem['min']:.1f}MB (min) → {mem['peak_gb']:.2f}GB (peak) → "
            f"{mem['avg']:.1f}MB (avg)"
        )

        print()
        print("CPU Usage:")
        cpu = summary["cpu"]
        print(f"  {cpu['avg_percent']:.1f}% (avg), {cpu['max_percent']:.1f}% (max)")

        print()
        print("=" * 70 + "\n")


class ProcessMonitor:
    """Monitor a subprocess"""

    def __init__(self, command: list, monitor_interval: float = 1.0):
        self.command = command
        self.monitor_interval = monitor_interval
        self.monitor = PerformanceMonitor(interval=monitor_interval)

    def run(self, output_file: Optional[Path] = None) -> Tuple[int, Dict]:
        """Run subprocess with performance monitoring

        Returns: (exit_code, performance_summary)
        """
        if output_file:
            self.monitor.output_file = output_file

        print(f"Running: {' '.join(self.command)}")
        print()

        self.monitor.start()

        try:
            result = subprocess.run(self.command, check=False)
            exit_code = result.returncode
        except Exception as e:
            print(f"❌ Error running command: {e}")
            exit_code = 1

        summary = self.monitor.stop()

        return exit_code, summary


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Monitor performance during command execution")

    parser.add_argument("command", nargs="+", help="Command to run")

    parser.add_argument(
        "-i",
        "--interval",
        type=float,
        default=1.0,
        help="Monitor sampling interval (seconds)",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file for monitoring data",
    )

    parser.add_argument(
        "--verify-gates",
        action="store_true",
        help="Verify performance gates after completion",
    )

    args = parser.parse_args()

    # Run with monitoring
    monitor = ProcessMonitor(args.command, monitor_interval=args.interval)
    exit_code, summary = monitor.run(output_file=args.output)

    # Print summary
    if summary:
        monitor.monitor.print_summary(summary)

    # Verify gates if requested
    if args.verify_gates and "peak_gb" in summary.get("memory", {}).get("rss_mb", {}):
        print("Verifying performance gates...")
        metrics = {
            "peak_rss_gb": summary["memory"]["rss_mb"]["peak_gb"],
        }

        # Save metrics for gate verification
        metrics_file = Path("metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(metrics, f)

        # Run gate verification
        subprocess.run(
            ["python", "scripts/verify_gates.py", str(metrics_file)],
            check=False,
        )

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
