"""
E2E Test Configuration & Fixtures
Provides sample data, temporary directories, and performance tracking
"""

import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Generator
from unittest.mock import MagicMock

import numpy as np
import pytest

# Configure logging for E2E tests
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# FIXTURES: Sample Data & Test Resources
# ============================================================================


@pytest.fixture
def sample_video_5min(tmp_path) -> Path:
    """Create a mock 5-minute video file for testing

    Returns a Path to a placeholder video file (actual video generation
    would be complex; this provides the path structure for testing)
    """
    video_file = tmp_path / "sample_5min.mp4"

    # Create placeholder file with reasonable size
    video_file.write_bytes(b"MOCK_VIDEO_DATA" * 10000)

    logger.info(f"Created sample video: {video_file}")
    return video_file


@pytest.fixture
def sample_video_30min(tmp_path) -> Path:
    """Create a mock 30-minute video file for performance testing"""
    video_file = tmp_path / "sample_30min.mp4"

    # Create larger placeholder
    video_file.write_bytes(b"MOCK_VIDEO_DATA" * 50000)

    logger.info(f"Created sample video: {video_file}")
    return video_file


@pytest.fixture
def sample_video_list(tmp_path) -> list:
    """Create 3 mock video files for concurrent testing"""
    videos = []
    for i in range(3):
        video_file = tmp_path / f"sample_video_{i}.mp4"
        video_file.write_bytes(b"MOCK_VIDEO_DATA" * 10000)
        videos.append(video_file)

    logger.info(f"Created {len(videos)} sample videos")
    return videos


@pytest.fixture
def sample_script() -> Dict[str, str]:
    """Provide a sample screenplay/script for script-to-timeline testing"""
    return {
        "title": "Test Video",
        "scenes": [
            {
                "number": "1",
                "heading": "INT. OFFICE - DAY",
                "description": "A professional opens their laptop",
                "characters": ["JOHN"],
                "duration_estimate": 10.0,
            },
            {
                "number": "2",
                "heading": "INT. OFFICE - CONTINUOUS",
                "description": "John types and stares at screen",
                "characters": ["JOHN"],
                "duration_estimate": 15.0,
            },
            {
                "number": "3",
                "heading": "INT. OFFICE - LATER",
                "description": "John celebrates success",
                "characters": ["JOHN"],
                "duration_estimate": 8.0,
            },
        ],
    }


@pytest.fixture
def sample_captions() -> list:
    """Provide sample caption data for caption export testing"""
    return [
        {"timestamp": 0.0, "text": "Hello world", "confidence": 0.95},
        {"timestamp": 2.5, "text": "This is a test", "confidence": 0.92},
        {"timestamp": 5.0, "text": "Caption generation works", "confidence": 0.98},
    ]


# ============================================================================
# FIXTURES: Temporary Directories
# ============================================================================


@pytest.fixture
def tmp_exports(tmp_path) -> Path:
    """Provide temporary directory for export testing"""
    export_dir = tmp_path / "exports"
    export_dir.mkdir(exist_ok=True)

    logger.info(f"Created export directory: {export_dir}")
    return export_dir


@pytest.fixture
def tmp_cache(tmp_path) -> Path:
    """Provide temporary directory for cache testing"""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(exist_ok=True)

    logger.info(f"Created cache directory: {cache_dir}")
    return cache_dir


# ============================================================================
# FIXTURES: Performance Metrics Tracking
# ============================================================================


@pytest.fixture
def performance_tracker():
    """Track performance metrics during E2E tests

    Records timing, memory usage, and gate verification
    """

    class PerformanceTracker:
        def __init__(self):
            self.metrics = {}
            self.start_time = None
            self.start_memory = None

        def start(self, test_name: str):
            """Start tracking a test"""
            self.test_name = test_name
            self.start_time = time.time()
            self.metrics[test_name] = {
                "start_time": self.start_time,
                "duration": None,
                "status": "running",
            }
            logger.info(f"Performance tracking started: {test_name}")

        def stop(self):
            """Stop tracking and record duration"""
            if self.start_time is None:
                return

            duration = time.time() - self.start_time
            self.metrics[self.test_name]["duration"] = duration
            self.metrics[self.test_name]["status"] = "complete"

            logger.info(f"Performance tracking complete: {self.test_name} ({duration:.2f}s)")

        def record(self, metric_name: str, value: float, unit: str = ""):
            """Record a custom metric"""
            if self.test_name not in self.metrics:
                self.metrics[self.test_name] = {}

            self.metrics[self.test_name][metric_name] = {
                "value": value,
                "unit": unit,
            }
            logger.info(f"Metric recorded: {metric_name}={value}{unit}")

        def save_to_json(self, filepath: Path):
            """Save metrics to JSON file"""
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "w") as f:
                json.dump(self.metrics, f, indent=2, default=str)
            logger.info(f"Metrics saved to: {filepath}")

        def get_metrics(self) -> Dict:
            """Get all recorded metrics"""
            return self.metrics

    return PerformanceTracker()


@pytest.fixture
def gate_verifier():
    """Verify performance gates after tests

    Checks if recorded metrics meet defined thresholds
    """

    class GateVerifier:
        # Define all performance gates
        GATES = {
            "processing_speed_x": {
                "threshold": 30,
                "unit": "× realtime",
                "critical": True,
                "description": "Minimum 30x realtime processing speed",
                "direction": "min",
            },
            "peak_rss_gb": {
                "threshold": 16.0,
                "unit": "GB",
                "critical": True,
                "description": "Maximum 16GB peak memory usage",
            },
            "ui_memory_mb": {
                "threshold": 200,
                "unit": "MB",
                "critical": False,
                "description": "UI memory below 200MB",
            },
            "silence_sec_per_min": {
                "threshold": 0.5,
                "unit": "sec/min",
                "critical": False,
                "description": "Silence detection <0.5s per minute",
            },
            "transcription_rtf": {
                "threshold": 1.5,
                "unit": "RTF",
                "critical": False,
                "description": "Transcription <1.5x realtime",
            },
            "vjepa_sec_per_min": {
                "threshold": 5.0,
                "unit": "sec/min",
                "critical": False,
                "description": "V-JEPA <5s per minute",
            },
            "api_sec_per_min": {
                "threshold": 3.0,
                "unit": "sec/min",
                "critical": False,
                "description": "API calls <3s per minute",
            },
            "api_cost_per_min": {
                "threshold": 0.05,
                "unit": "$/min",
                "critical": False,
                "description": "Cost <$0.05 per minute",
            },
            "export_time_s": {
                "threshold": 2.0,
                "unit": "sec",
                "critical": False,
                "description": "Export completes in <2s",
            },
        }

        def __init__(self):
            self.results = {}

        def verify(self, gate_name: str, actual_value: float) -> bool:
            """Verify a single gate

            Returns True if gate passes, False otherwise
            """
            if gate_name not in self.GATES:
                logger.warning(f"Unknown gate: {gate_name}")
                return True

            gate = self.GATES[gate_name]
            threshold = gate["threshold"]
            is_critical = gate["critical"]
            direction = gate.get("direction", "max")

            if direction == "min":
                passed = actual_value >= threshold
                comparator = ">="
            else:
                passed = actual_value <= threshold
                comparator = "<="

            self.results[gate_name] = {
                "actual": actual_value,
                "threshold": threshold,
                "passed": passed,
                "critical": is_critical,
            }

            if passed:
                logger.info(
                    f"✓ {gate_name}: {actual_value}{gate['unit']} {comparator} {threshold}{gate['unit']}"
                )
            else:
                level = "ERROR" if is_critical else "WARNING"
                logger.warning(
                    f"✗ {gate_name}: {actual_value}{gate['unit']} {comparator} {threshold}{gate['unit']}"
                )

            return passed

        def verify_all(self, metrics: Dict[str, float]) -> bool:
            """Verify all provided metrics

            Returns True if all critical gates pass
            """
            all_passed = True
            critical_passed = True

            for gate_name, value in metrics.items():
                passed = self.verify(gate_name, value)
                all_passed = all_passed and passed

                if gate_name in self.GATES and self.GATES[gate_name]["critical"]:
                    critical_passed = critical_passed and passed

            return critical_passed

        def get_results(self) -> Dict:
            """Get verification results"""
            return self.results

        def save_to_json(self, filepath: Path):
            """Save verification results to JSON"""
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "w") as f:
                json.dump(self.results, f, indent=2)
            logger.info(f"Gate verification results saved to: {filepath}")

    return GateVerifier()


# ============================================================================
# FIXTURES: Pipeline Configuration
# ============================================================================


@pytest.fixture
def pipeline_config() -> Dict:
    """Provide default pipeline configuration for E2E tests"""
    return {
        "silence_threshold": 0.02,  # RMS threshold for silence
        "min_keep_duration": 0.5,  # Minimum segment to keep
        "padding": 0.1,  # Padding around keep windows
        "output_format": "edl",  # Default export format
        "export_bitrate": "5000k",  # Video bitrate for MP4
        "max_concurrent_tasks": 4,  # Parallel processing limit
    }


# ============================================================================
# FIXTURES: Mock Objects
# ============================================================================


@pytest.fixture
def mock_resolve_api():
    """Mock DaVinci Resolve API for testing"""
    mock = MagicMock()

    # Mock timeline operations
    mock.get_timeline.return_value = MagicMock(
        num_clips=0,
        duration=0,
    )
    mock.add_clip.return_value = True
    mock.apply_effect.return_value = True

    # Mock export
    mock.export_project.return_value = True

    return mock


# ============================================================================
# PYTEST HOOKS
# ============================================================================


def pytest_configure(config):
    """Configure pytest for E2E tests"""
    # Add custom markers
    config.addinivalue_line("markers", "e2e: mark test as an E2E test")
    config.addinivalue_line("markers", "critical: mark test as critical workflow")
    config.addinivalue_line("markers", "slow: mark test as slow running")


def pytest_collection_modifyitems(config, items):
    """Automatically mark E2E tests"""
    for item in items:
        # Mark all tests in this directory as E2E
        if "e2e" in str(item.fspath):
            item.add_marker(pytest.mark.e2e)


# ============================================================================
# SESSION FIXTURES (Run once per session)
# ============================================================================


@pytest.fixture(scope="session")
def e2e_session_setup():
    """Set up E2E test session

    Runs once at the beginning of E2E test session
    """
    logger.info("=" * 70)
    logger.info("E2E Test Session Starting")
    logger.info("=" * 70)

    # Verify test environment
    env = os.getenv("CI", "false").lower() == "true"
    logger.info(f"CI Environment: {env}")

    yield

    # Cleanup after session
    logger.info("=" * 70)
    logger.info("E2E Test Session Complete")
    logger.info("=" * 70)
