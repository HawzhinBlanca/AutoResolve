#!/usr/bin/env python3
"""
Benchmark Runner - Execute and track performance tests
Runs comprehensive benchmarks for all core components
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


class BenchmarkRunner:
    """Execute and track benchmark tests"""

    # Define benchmark suites
    SUITES = {
        "silence": {
            "name": "Silence Detection",
            "tests": [
                "tests/ops/test_silence.py::test_silence_performance",
            ],
            "timeout": 300,
        },
        "embeddings": {
            "name": "Video Embeddings",
            "tests": [
                "tests/embedders/test_vjepa_embedder.py::test_vjepa_performance",
                "tests/embedders/test_clip_embedder.py::test_clip_performance",
            ],
            "timeout": 600,
        },
        "director": {
            "name": "Creative Director",
            "tests": [
                "tests/director/test_director_performance.py",
            ],
            "timeout": 300,
        },
        "broll": {
            "name": "B-roll Selection",
            "tests": [
                "tests/broll/test_selector_performance.py",
            ],
            "timeout": 300,
        },
        "export": {
            "name": "Export Operations",
            "tests": [
                "tests/services/test_export_performance.py",
            ],
            "timeout": 180,
        },
        "e2e": {
            "name": "End-to-End Workflows",
            "tests": [
                "tests/e2e/test_00_e2e_template.py",
            ],
            "timeout": 900,
        },
    }

    def __init__(self, output_dir: Path = Path("benchmarks")):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
        self.start_time = None
        self.end_time = None

    def run_suite(self, suite_name: str, verbose: bool = False) -> bool:
        """Run a benchmark suite"""
        if suite_name not in self.SUITES:
            print(f"❌ Unknown suite: {suite_name}")
            print(f"Available: {', '.join(self.SUITES.keys())}")
            return False

        suite = self.SUITES[suite_name]
        print(f"\n{'=' * 70}")
        print(f"📊 {suite['name'].upper()}")
        print(f"{'=' * 70}")

        suite_results = {
            "name": suite["name"],
            "tests": [],
            "start_time": datetime.now().isoformat(),
            "status": "running",
        }

        all_passed = True

        for test_path in suite["tests"]:
            print(f"\nRunning: {test_path}")

            test_result = self._run_test(test_path, suite["timeout"], verbose)

            suite_results["tests"].append(test_result)

            if not test_result["passed"]:
                all_passed = False

        suite_results["end_time"] = datetime.now().isoformat()
        suite_results["status"] = "passed" if all_passed else "failed"

        self.results[suite_name] = suite_results

        # Print summary
        passed = sum(1 for t in suite_results["tests"] if t["passed"])
        total = len(suite_results["tests"])

        print(f"\n{'─' * 70}")
        print(f"Summary: {passed}/{total} tests passed")
        print(f"{'─' * 70}")

        return all_passed

    def _run_test(self, test_path: str, timeout: int, verbose: bool = False) -> Dict:
        """Run a single benchmark test"""
        start = time.time()

        try:
            cmd = [
                "pytest",
                test_path,
                "-v",
                "--benchmark-json=temp_benchmark.json",
                f"--timeout={timeout}",
            ]

            if not verbose:
                cmd.append("-q")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout + 30,
            )

            elapsed = time.time() - start

            # Load benchmark results
            benchmark_data = {}
            if Path("temp_benchmark.json").exists():
                with open("temp_benchmark.json") as f:
                    benchmark_data = json.load(f)
                Path("temp_benchmark.json").unlink()

            passed = result.returncode == 0

            return {
                "test": test_path,
                "passed": passed,
                "elapsed_seconds": elapsed,
                "exit_code": result.returncode,
                "benchmark_data": benchmark_data,
                "stdout": result.stdout[:500] if not verbose else result.stdout,
                "stderr": result.stderr[:500] if result.stderr else "",
            }

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start

            return {
                "test": test_path,
                "passed": False,
                "elapsed_seconds": elapsed,
                "exit_code": -1,
                "benchmark_data": {},
                "stdout": f"Test timeout after {timeout}s",
                "stderr": "TimeoutError",
            }

        except Exception as e:
            elapsed = time.time() - start

            return {
                "test": test_path,
                "passed": False,
                "elapsed_seconds": elapsed,
                "exit_code": -1,
                "benchmark_data": {},
                "stdout": "",
                "stderr": str(e),
            }

    def run_all(self, verbose: bool = False) -> bool:
        """Run all benchmark suites"""
        print("\n" + "=" * 70)
        print("🏃 COMPREHENSIVE BENCHMARK SUITE")
        print("=" * 70)

        self.start_time = time.time()

        all_passed = True

        for suite_name in sorted(self.SUITES.keys()):
            if not self.run_suite(suite_name, verbose):
                all_passed = False

        self.end_time = time.time()

        return all_passed

    def run_specific(self, patterns: List[str], verbose: bool = False) -> bool:
        """Run benchmarks matching patterns"""
        matching_suites = []

        for pattern in patterns:
            for suite_name in self.SUITES.keys():
                if pattern.lower() in suite_name.lower():
                    matching_suites.append(suite_name)

        if not matching_suites:
            print(f"❌ No suites matching patterns: {patterns}")
            return False

        all_passed = True

        for suite_name in matching_suites:
            if not self.run_suite(suite_name, verbose):
                all_passed = False

        return all_passed

    def save_results(self) -> Path:
        """Save benchmark results to JSON"""
        results_file = (
            self.output_dir / f"benchmarks_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )

        report = {
            "timestamp": datetime.now().isoformat(),
            "total_duration": (
                self.end_time - self.start_time if self.end_time and self.start_time else None
            ),
            "suites": self.results,
        }

        with open(results_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        print(f"\n✅ Results saved to: {results_file}")

        return results_file

    def print_summary(self):
        """Print summary report"""
        if not self.results:
            print("No results to summarize")
            return

        print("\n" + "=" * 70)
        print("📈 BENCHMARK SUMMARY")
        print("=" * 70 + "\n")

        total_suites = len(self.results)
        passed_suites = sum(1 for r in self.results.values() if r["status"] == "passed")

        print(f"Suites: {passed_suites}/{total_suites} passed")
        print()

        for suite_name, suite_result in sorted(self.results.items()):
            status = "✅" if suite_result["status"] == "passed" else "❌"
            passed = sum(1 for t in suite_result["tests"] if t["passed"])
            total = len(suite_result["tests"])

            print(f"{status} {suite_result['name']:30s} {passed}/{total} tests passed")

            # Show timing
            start = datetime.fromisoformat(suite_result["start_time"])
            end = datetime.fromisoformat(suite_result["end_time"])
            duration = (end - start).total_seconds()

            print(f"   Duration: {duration:.2f}s")

        print()

        if self.start_time and self.end_time:
            total_duration = self.end_time - self.start_time
            print(f"Total Duration: {total_duration:.2f}s")

        print("=" * 70 + "\n")

    def verify_gates(self):
        """Verify performance gates from benchmark results"""
        print("\n" + "=" * 70)
        print("🚪 PERFORMANCE GATE VERIFICATION")
        print("=" * 70 + "\n")

        gates_file = Path("metrics.json")

        if gates_file.exists():
            print(f"Loading metrics from: {gates_file}")

            subprocess.run(
                ["python", "scripts/verify_gates.py", str(gates_file)],
                check=False,
            )
        else:
            print(f"⚠️ No metrics file found at {gates_file}")
            print("Run E2E tests first to generate metrics")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Run comprehensive benchmark tests")

    parser.add_argument(
        "suite",
        nargs="?",
        default="all",
        help="Benchmark suite to run (all, silence, embeddings, director, broll, export, e2e)",
    )

    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to file",
    )

    parser.add_argument(
        "--verify-gates",
        action="store_true",
        help="Verify performance gates after benchmarks",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="benchmarks",
        help="Output directory for results",
    )

    args = parser.parse_args()

    runner = BenchmarkRunner(Path(args.output))

    # Run benchmarks
    if args.suite == "all":
        success = runner.run_all(verbose=args.verbose)
    else:
        success = runner.run_specific([args.suite], verbose=args.verbose)

    # Print summary
    runner.print_summary()

    # Verify gates if requested
    if args.verify_gates:
        runner.verify_gates()

    # Save results
    if not args.no_save:
        runner.save_results()

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
