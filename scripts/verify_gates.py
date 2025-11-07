#!/usr/bin/env python3
"""
Performance Gate Verification Script
Verifies metrics.json against defined performance gates
Used in CI/CD pipeline to enforce performance requirements

Usage:
    python scripts/verify_gates.py metrics.json
    python scripts/verify_gates.py metrics.json --strict
"""

import json
import sys
from pathlib import Path
from typing import Dict, Tuple


class GateVerifier:
    """Verify performance gates from metrics file"""

    # Define all performance gates
    GATES = {
        "processing_speed_x": {
            "threshold": 30,
            "unit": "× realtime",
            "critical": True,
            "description": "Minimum 30x realtime processing speed",
            "direction": ">=",  # Higher is better
        },
        "peak_rss_gb": {
            "threshold": 16.0,
            "unit": "GB",
            "critical": True,
            "description": "Maximum 16GB peak memory usage",
            "direction": "<=",  # Lower is better
        },
        "ui_memory_mb": {
            "threshold": 200,
            "unit": "MB",
            "critical": False,
            "description": "UI memory below 200MB",
            "direction": "<=",
        },
        "silence_sec_per_min": {
            "threshold": 0.5,
            "unit": "sec/min",
            "critical": False,
            "description": "Silence detection <0.5s per minute",
            "direction": "<=",
        },
        "transcription_rtf": {
            "threshold": 1.5,
            "unit": "RTF",
            "critical": False,
            "description": "Transcription <1.5x realtime",
            "direction": "<=",
        },
        "vjepa_sec_per_min": {
            "threshold": 5.0,
            "unit": "sec/min",
            "critical": False,
            "description": "V-JEPA <5s per minute",
            "direction": "<=",
        },
        "api_sec_per_min": {
            "threshold": 3.0,
            "unit": "sec/min",
            "critical": False,
            "description": "API calls <3s per minute",
            "direction": "<=",
        },
        "api_cost_per_min": {
            "threshold": 0.05,
            "unit": "$/min",
            "critical": False,
            "description": "Cost <$0.05 per minute",
            "direction": "<=",
        },
        "export_time_s": {
            "threshold": 2.0,
            "unit": "sec",
            "critical": False,
            "description": "Export completes in <2s",
            "direction": "<=",
        },
    }

    def __init__(self):
        self.results = {}
        self.passed_gates = 0
        self.failed_gates = 0
        self.critical_failed = False

    def verify_metric(self, gate_name: str, actual_value: float) -> bool:
        """Verify a single metric against gate threshold

        Returns True if gate passes, False otherwise
        """
        if gate_name not in self.GATES:
            print(f"⚠️  Unknown gate: {gate_name}")
            return True

        gate = self.GATES[gate_name]
        threshold = gate["threshold"]
        is_critical = gate["critical"]
        direction = gate["direction"]

        # Check if value passes gate
        if direction == ">=":
            passed = actual_value >= threshold
        else:  # "<="
            passed = actual_value <= threshold

        self.results[gate_name] = {
            "actual": actual_value,
            "threshold": threshold,
            "unit": gate["unit"],
            "passed": passed,
            "critical": is_critical,
            "description": gate["description"],
        }

        if passed:
            self.passed_gates += 1
            status = "✅ PASS"
        else:
            self.failed_gates += 1
            if is_critical:
                self.critical_failed = True
            status = "❌ FAIL"

        # Format output
        margin = ""
        if passed:
            if direction == ">=":
                margin = f" (+{actual_value - threshold:.2f})"
            else:
                margin = f" ({threshold - actual_value:.2f} remaining)"

        print(
            f"{status} {gate_name}: {actual_value}{gate['unit']} {direction} {threshold}{gate['unit']}{margin}"
        )

        return passed

    def verify_all(self, metrics: Dict[str, float]) -> bool:
        """Verify all provided metrics

        Returns True if all critical gates pass
        """
        print("\n" + "=" * 70)
        print("PERFORMANCE GATE VERIFICATION")
        print("=" * 70 + "\n")

        for gate_name, value in metrics.items():
            self.verify_metric(gate_name, value)

        print("\n" + "=" * 70)
        print(f"Results: {self.passed_gates} passed, {self.failed_gates} failed")
        print("=" * 70 + "\n")

        return not self.critical_failed

    def get_report(self) -> Dict:
        """Get verification report"""
        return {
            "passed": self.passed_gates,
            "failed": self.failed_gates,
            "critical_failed": self.critical_failed,
            "results": self.results,
        }

    def save_report(self, filepath: Path):
        """Save report to JSON file"""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.get_report(), f, indent=2)
        print(f"Report saved to: {filepath}")


def load_metrics(filepath: Path) -> Dict[str, float]:
    """Load metrics from JSON file"""
    if not filepath.exists():
        print(f"Error: Metrics file not found: {filepath}")
        sys.exit(1)

    try:
        with open(filepath, "r") as f:
            data = json.load(f)
        return data
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in {filepath}")
        sys.exit(1)


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Usage: python verify_gates.py <metrics.json> [--strict]")
        print("\nVerifies performance gates from E2E test metrics")
        print("  metrics.json: Path to metrics JSON file")
        print("  --strict: Fail on any gate violation (not just critical)")
        sys.exit(1)

    metrics_file = Path(sys.argv[1])
    strict_mode = "--strict" in sys.argv

    # Load metrics
    print(f"Loading metrics from: {metrics_file}")
    metrics = load_metrics(metrics_file)

    if not metrics:
        print("Warning: No metrics found in file")
        sys.exit(0)

    # Verify gates
    verifier = GateVerifier()
    critical_passed = verifier.verify_all(metrics)

    # Save report
    report_file = metrics_file.parent / "gate_verification_report.json"
    verifier.save_report(report_file)

    # Determine exit code
    if strict_mode:
        # Strict mode: fail on any gate violation
        exit_code = 0 if verifier.failed_gates == 0 else 1
    else:
        # Normal mode: fail only on critical gate violations
        exit_code = 0 if critical_passed else 1

    if exit_code != 0:
        print("\n⚠️  Performance gates FAILED")
        sys.exit(1)
    else:
        print("\n✅ Performance gates PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
