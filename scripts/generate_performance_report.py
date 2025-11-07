#!/usr/bin/env python3
"""
Generate Performance Report from E2E Test Metrics
Creates a comprehensive markdown report showing test results and performance analysis
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


class PerformanceReportGenerator:
    """Generate comprehensive performance reports from metrics"""

    # Gate thresholds (must match verify_gates.py)
    GATES = {
        "processing_speed_x": {
            "threshold": 30,
            "unit": "× realtime",
            "critical": True,
            "description": "Minimum 30x realtime processing speed",
            "direction": ">=",
        },
        "peak_rss_gb": {
            "threshold": 16.0,
            "unit": "GB",
            "critical": True,
            "description": "Maximum 16GB peak memory usage",
            "direction": "<=",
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
        self.metrics = {}
        self.report = []

    def load_metrics(self, filepath: Path) -> bool:
        """Load metrics from JSON file"""
        if not filepath.exists():
            print(f"Error: Metrics file not found: {filepath}")
            return False

        try:
            with open(filepath, "r") as f:
                self.metrics = json.load(f)
            return True
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in {filepath}: {e}")
            return False

    def add_header(self):
        """Add report header"""
        self.report.append("# E2E Performance Test Report")
        self.report.append("")
        self.report.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
        self.report.append("")

    def add_summary(self):
        """Add executive summary"""
        self.report.append("## Summary")
        self.report.append("")

        if not self.metrics:
            self.report.append("No metrics data available.")
            return

        # Count metrics and gates
        metric_count = len(self.metrics)
        critical_count = sum(
            1 for m in self.metrics if m in self.GATES and self.GATES[m]["critical"]
        )

        self.report.append(f"- **Total Metrics Tracked**: {metric_count}")
        self.report.append(f"- **Critical Gates**: {critical_count}")
        self.report.append("")

    def add_metrics_table(self):
        """Add metrics table with pass/fail status"""
        if not self.metrics:
            return

        self.report.append("## Performance Metrics")
        self.report.append("")

        # Check if we have gate verification results
        has_gate_file = Path("gate_verification_report.json").exists()

        self.report.append("| Metric | Value | Threshold | Direction | Status | Type |")
        self.report.append("|--------|-------|-----------|-----------|--------|------|")

        passed = 0
        failed = 0

        for metric_name, value in sorted(self.metrics.items()):
            if metric_name not in self.GATES:
                continue

            gate = self.GATES[metric_name]
            threshold = gate["threshold"]
            unit = gate["unit"]
            direction = gate["direction"]
            gate_type = "🔴 Critical" if gate["critical"] else "🟡 Warning"

            # Determine pass/fail
            if direction == ">=":
                passed_gate = value >= threshold
            else:  # "<="
                passed_gate = value <= threshold

            status = "✅ PASS" if passed_gate else "❌ FAIL"

            if passed_gate:
                passed += 1
            else:
                failed += 1

            self.report.append(
                f"| {metric_name} | {value:.2f}{unit} | "
                f"{threshold:.2f}{unit} | {direction} | {status} | {gate_type} |"
            )

        self.report.append("")
        self.report.append(f"**Results**: {passed} passed, {failed} failed")
        self.report.append("")

    def add_gate_descriptions(self):
        """Add detailed gate descriptions"""
        self.report.append("## Performance Gates")
        self.report.append("")
        self.report.append("### Critical Gates (Must Pass)")
        self.report.append("")

        for gate_name, gate_info in self.GATES.items():
            if not gate_info["critical"]:
                continue

            value = self.metrics.get(gate_name, "N/A")
            threshold = gate_info["threshold"]
            unit = gate_info["unit"]

            if value != "N/A":
                if gate_info["direction"] == ">=":
                    passed = value >= threshold
                else:
                    passed = value <= threshold
                status = "✅" if passed else "❌"
            else:
                status = "⚠️"

            self.report.append(f"#### {status} {gate_name}")
            self.report.append("")
            self.report.append(f"- **Description**: {gate_info['description']}")
            self.report.append(f"- **Threshold**: {threshold}{unit}")
            self.report.append(f"- **Current Value**: {value}{unit if value != 'N/A' else ''}")
            self.report.append("")

        self.report.append("### Non-Critical Gates (Best Effort)")
        self.report.append("")

        for gate_name, gate_info in self.GATES.items():
            if gate_info["critical"]:
                continue

            value = self.metrics.get(gate_name, "N/A")
            threshold = gate_info["threshold"]
            unit = gate_info["unit"]

            if value != "N/A":
                if gate_info["direction"] == ">=":
                    passed = value >= threshold
                else:
                    passed = value <= threshold
                status = "✅" if passed else "⚠️"
            else:
                status = "❓"

            self.report.append(f"#### {status} {gate_name}")
            self.report.append("")
            self.report.append(f"- **Description**: {gate_info['description']}")
            self.report.append(f"- **Threshold**: {threshold}{unit}")
            self.report.append(f"- **Current Value**: {value}{unit if value != 'N/A' else ''}")
            self.report.append("")

    def add_analysis(self):
        """Add performance analysis and recommendations"""
        self.report.append("## Performance Analysis")
        self.report.append("")

        if not self.metrics:
            self.report.append("No metrics available for analysis.")
            return

        # Analyze processing speed
        if "processing_speed_x" in self.metrics:
            speed = self.metrics["processing_speed_x"]
            self.report.append("### Processing Speed")
            self.report.append("")
            self.report.append(f"Current: **{speed:.1f}x realtime**")
            self.report.append("")

            if speed >= 900:
                self.report.append(
                    "✅ **Excellent** - Far exceeds target (30x minimum, 900x target)"
                )
            elif speed >= 300:
                self.report.append("✅ **Good** - Exceeds target")
            elif speed >= 30:
                self.report.append("⚠️ **Acceptable** - Meets minimum but below target")
            else:
                self.report.append("❌ **Below Minimum** - Performance optimization needed")

            self.report.append("")

        # Analyze memory usage
        if "peak_rss_gb" in self.metrics:
            memory = self.metrics["peak_rss_gb"]
            self.report.append("### Memory Usage")
            self.report.append("")
            self.report.append(f"Peak RSS: **{memory:.2f} GB**")
            self.report.append("")

            if memory <= 8:
                self.report.append("✅ **Excellent** - Low memory footprint")
            elif memory <= 12:
                self.report.append("✅ **Good** - Well within limits")
            elif memory <= 16:
                self.report.append("⚠️ **Acceptable** - At limit")
            else:
                self.report.append("❌ **Exceeds Limit** - Memory optimization needed")

            self.report.append("")

        # Recommendations
        self.report.append("### Recommendations")
        self.report.append("")

        recommendations = []

        if self.metrics.get("processing_speed_x", 900) < 100:
            recommendations.append(
                "- Optimize embedder batch sizes (increase CLIP_BATCH_SIZE in conf/embeddings.ini)"
            )
            recommendations.append("- Enable GPU acceleration for embedders")
            recommendations.append("- Profile code to identify bottlenecks")

        if self.metrics.get("peak_rss_gb", 16) > 14:
            recommendations.append("- Enable memory-safe mode (VJEPA_MEMORY_SAFE=true)")
            recommendations.append("- Reduce batch sizes for V-JEPA embedder")
            recommendations.append("- Implement segment-based processing to reduce peak memory")

        if self.metrics.get("transcription_rtf", 1.5) > 1.0:
            recommendations.append("- Optimize speech recognition pipeline")
            recommendations.append("- Consider using faster whisper models")

        if recommendations:
            for rec in recommendations:
                self.report.append(rec)
        else:
            self.report.append("✅ All metrics within acceptable ranges - no optimization needed")

        self.report.append("")

    def add_next_steps(self):
        """Add next steps and action items"""
        self.report.append("## Next Steps")
        self.report.append("")
        self.report.append("1. **Review Gate Results**: Check if all critical gates passed")
        self.report.append("2. **Monitor Trends**: Compare with previous baseline results")
        self.report.append("3. **Optimize if Needed**: Apply recommendations if gates are at risk")
        self.report.append("4. **Document Changes**: Update performance notes for CI logs")
        self.report.append("")

    def add_footer(self):
        """Add report footer with metadata"""
        self.report.append("---")
        self.report.append("")
        self.report.append("*Report generated by `scripts/generate_performance_report.py`*")
        self.report.append("")
        self.report.append(
            "For more information on performance gates, see `scripts/verify_gates.py`"
        )

    def generate(self, filepath: Path) -> str:
        """Generate complete report"""
        self.add_header()
        self.add_summary()
        self.add_metrics_table()
        self.add_gate_descriptions()
        self.add_analysis()
        self.add_next_steps()
        self.add_footer()

        report_text = "\n".join(self.report)
        return report_text

    def save_report(self, filepath: Path):
        """Save report to markdown file"""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            f.write("\n".join(self.report))
        print(f"Report saved to: {filepath}")


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Usage: python generate_performance_report.py <metrics.json>")
        print("\nGenerates comprehensive performance report from E2E test metrics")
        print("  metrics.json: Path to metrics JSON file from pytest-benchmark")
        sys.exit(1)

    metrics_file = Path(sys.argv[1])

    # Generate report
    generator = PerformanceReportGenerator()

    if not generator.load_metrics(metrics_file):
        sys.exit(1)

    report = generator.generate(metrics_file)
    print(report)

    # Save to file
    report_file = metrics_file.parent / "performance_report.md"
    generator.save_report(report_file)


if __name__ == "__main__":
    main()
