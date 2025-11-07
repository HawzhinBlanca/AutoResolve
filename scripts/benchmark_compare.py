#!/usr/bin/env python3
"""
Benchmark Comparison Tool
Compare performance metrics across multiple benchmark runs
Helps identify regressions and performance trends
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


class BenchmarkComparator:
    """Compare benchmark results across multiple runs"""

    def __init__(self):
        self.runs = {}

    def load_run(self, filepath: Path, label: str = None) -> bool:
        """Load a benchmark run from JSON file"""
        if not filepath.exists():
            print(f"❌ File not found: {filepath}")
            return False

        try:
            with open(filepath) as f:
                data = json.load(f)

            if label is None:
                label = filepath.stem

            self.runs[label] = data

            print(f"✅ Loaded {label} from {filepath}")
            return True

        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON in {filepath}: {e}")
            return False

    def compare_memory(self) -> Dict:
        """Compare memory usage across runs"""
        if len(self.runs) < 2:
            print("❌ Need at least 2 runs to compare")
            return {}

        results = {}

        for suite_name in self._get_all_suites():
            suite_results = {}

            for label, run in self.runs.items():
                suite_data = run.get("suites", {}).get(suite_name, {})

                # Extract memory info from tests
                memory_mb = None

                for test in suite_data.get("tests", []):
                    benchmark = test.get("benchmark_data", {})
                    # Try to extract memory from benchmark data
                    if "max_rss" in benchmark:
                        memory_mb = benchmark["max_rss"] / 1024 / 1024

                if memory_mb is not None:
                    suite_results[label] = memory_mb

            if suite_results:
                results[suite_name] = suite_results

        return results

    def compare_execution_time(self) -> Dict:
        """Compare execution times across runs"""
        if len(self.runs) < 2:
            print("❌ Need at least 2 runs to compare")
            return {}

        results = {}

        for suite_name in self._get_all_suites():
            suite_results = {}

            for label, run in self.runs.items():
                suite_data = run.get("suites", {}).get(suite_name, {})

                total_time = 0
                for test in suite_data.get("tests", []):
                    total_time += test.get("elapsed_seconds", 0)

                if total_time > 0:
                    suite_results[label] = total_time

            if suite_results:
                results[suite_name] = suite_results

        return results

    def compare_pass_rate(self) -> Dict:
        """Compare test pass rates across runs"""
        if len(self.runs) < 2:
            print("❌ Need at least 2 runs to compare")
            return {}

        results = {}

        for suite_name in self._get_all_suites():
            suite_results = {}

            for label, run in self.runs.items():
                suite_data = run.get("suites", {}).get(suite_name, {})

                tests = suite_data.get("tests", [])
                if not tests:
                    continue

                passed = sum(1 for t in tests if t.get("passed", False))
                total = len(tests)
                pass_rate = (passed / total * 100) if total > 0 else 0

                suite_results[label] = pass_rate

            if suite_results:
                results[suite_name] = suite_results

        return results

    def detect_regressions(self, threshold_percent: float = 5.0) -> List[Dict]:
        """Detect performance regressions between runs"""
        if len(self.runs) < 2:
            print("❌ Need at least 2 runs to compare")
            return []

        regressions = []

        # Get time comparisons
        time_comparisons = self.compare_execution_time()

        for suite_name, times in time_comparisons.items():
            if len(times) < 2:
                continue

            labels = sorted(times.keys())
            base_time = times[labels[0]]
            current_time = times[labels[-1]]

            percent_change = ((current_time - base_time) / base_time) * 100

            if percent_change > threshold_percent:
                regressions.append(
                    {
                        "type": "execution_time",
                        "suite": suite_name,
                        "base_run": labels[0],
                        "current_run": labels[-1],
                        "base_value": base_time,
                        "current_value": current_time,
                        "percent_change": percent_change,
                        "severity": "🔴 CRITICAL" if percent_change > 20 else "🟡 WARNING",
                    }
                )

        # Get memory comparisons
        memory_comparisons = self.compare_memory()

        for suite_name, memories in memory_comparisons.items():
            if len(memories) < 2:
                continue

            labels = sorted(memories.keys())
            base_memory = memories[labels[0]]
            current_memory = memories[labels[-1]]

            percent_change = ((current_memory - base_memory) / base_memory) * 100

            if percent_change > threshold_percent:
                regressions.append(
                    {
                        "type": "memory",
                        "suite": suite_name,
                        "base_run": labels[0],
                        "current_run": labels[-1],
                        "base_value": base_memory,
                        "current_value": current_memory,
                        "percent_change": percent_change,
                        "severity": "🔴 CRITICAL" if percent_change > 15 else "🟡 WARNING",
                    }
                )

        return regressions

    def _get_all_suites(self) -> set:
        """Get all suite names across all runs"""
        suites = set()

        for run in self.runs.values():
            suites.update(run.get("suites", {}).keys())

        return suites

    def print_memory_comparison(self):
        """Print memory usage comparison"""
        comparison = self.compare_memory()

        if not comparison:
            print("No memory data available")
            return

        print("\n" + "=" * 80)
        print("📊 MEMORY USAGE COMPARISON")
        print("=" * 80 + "\n")

        for suite_name, memories in sorted(comparison.items()):
            print(f"{suite_name}:")

            labels = sorted(memories.keys())

            for label in labels:
                memory_mb = memories[label]
                memory_gb = memory_mb / 1024

                print(f"  {label:20s}: {memory_mb:8.1f} MB ({memory_gb:.2f} GB)")

            if len(labels) >= 2:
                change = memories[labels[-1]] - memories[labels[0]]
                change_percent = (change / memories[labels[0]]) * 100

                symbol = "📈" if change > 0 else "📉"
                print(f"  {symbol} Change: {change:+.1f} MB ({change_percent:+.1f}%)\n")

        print("=" * 80 + "\n")

    def print_time_comparison(self):
        """Print execution time comparison"""
        comparison = self.compare_execution_time()

        if not comparison:
            print("No execution time data available")
            return

        print("\n" + "=" * 80)
        print("⏱️  EXECUTION TIME COMPARISON")
        print("=" * 80 + "\n")

        for suite_name, times in sorted(comparison.items()):
            print(f"{suite_name}:")

            labels = sorted(times.keys())

            for label in labels:
                time_sec = times[label]

                print(f"  {label:20s}: {time_sec:8.2f}s")

            if len(labels) >= 2:
                change = times[labels[-1]] - times[labels[0]]
                change_percent = (change / times[labels[0]]) * 100

                symbol = "📈" if change > 0 else "📉"
                print(f"  {symbol} Change: {change:+.2f}s ({change_percent:+.1f}%)\n")

        print("=" * 80 + "\n")

    def print_regression_report(self, threshold_percent: float = 5.0):
        """Print regression detection report"""
        regressions = self.detect_regressions(threshold_percent)

        print("\n" + "=" * 80)
        print("🚨 PERFORMANCE REGRESSION ANALYSIS")
        print("=" * 80 + "\n")

        if not regressions:
            print(f"✅ No regressions detected (threshold: {threshold_percent}%)\n")
            return

        print(f"⚠️  Found {len(regressions)} potential regressions:\n")

        for reg in sorted(regressions, key=lambda x: abs(x["percent_change"]), reverse=True):
            print(f"{reg['severity']} {reg['type'].upper()}: {reg['suite']}")
            print(f"    {reg['base_run']:20s}: {reg['base_value']:.2f}")
            print(f"    {reg['current_run']:20s}: {reg['current_value']:.2f}")
            print(f"    Change: {reg['percent_change']:+.1f}%\n")

        print("=" * 80 + "\n")

    def print_summary(self):
        """Print full comparison summary"""
        print("\n" + "=" * 80)
        print("📋 BENCHMARK COMPARISON SUMMARY")
        print("=" * 80 + "\n")

        print(f"Loaded runs: {', '.join(self.runs.keys())}")
        print()

        # Count tests
        total_tests = 0
        total_passed = 0

        for run in self.runs.values():
            for suite in run.get("suites", {}).values():
                for test in suite.get("tests", []):
                    total_tests += 1
                    if test.get("passed"):
                        total_passed += 1

        print(f"Total tests: {total_passed}/{total_tests} passed")
        print()

        print("=" * 80 + "\n")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Compare benchmark results across multiple runs")

    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="Benchmark JSON files to compare",
    )

    parser.add_argument(
        "-l",
        "--labels",
        nargs="+",
        help="Labels for each file (default: filenames)",
    )

    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=5.0,
        help="Regression threshold percent (default: 5%%)",
    )

    parser.add_argument(
        "--memory",
        action="store_true",
        help="Show memory comparison only",
    )

    parser.add_argument(
        "--time",
        action="store_true",
        help="Show execution time comparison only",
    )

    parser.add_argument(
        "--regressions",
        action="store_true",
        help="Show regression detection only",
    )

    args = parser.parse_args()

    # Load benchmark files
    comparator = BenchmarkComparator()

    labels = args.labels if args.labels else None

    for i, filepath in enumerate(args.files):
        label = labels[i] if labels and i < len(labels) else None

        if not comparator.load_run(filepath, label):
            sys.exit(1)

    # Print reports
    show_all = not (args.memory or args.time or args.regressions)

    if args.memory or show_all:
        comparator.print_memory_comparison()

    if args.time or show_all:
        comparator.print_time_comparison()

    if args.regressions or show_all:
        comparator.print_regression_report(args.threshold)

    if show_all:
        comparator.print_summary()


if __name__ == "__main__":
    main()
