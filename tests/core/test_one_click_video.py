"""High-confidence unit coverage for src/core/one_click_video.py."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from pytest import MonkeyPatch


class _StubSentenceTransformer:
    """Lightweight fallback to avoid heavyweight torch dependency at import time."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def encode(self, texts):
        return [[1.0] * len(texts)] * len(texts)


pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def one_click_module():
    """Loads one_click_video with lightweight sentence-transformer stub and restores imports."""
    patch = MonkeyPatch()
    stub_module = SimpleNamespace(SentenceTransformer=_StubSentenceTransformer)
    patch.setitem(sys.modules, "sentence_transformers", stub_module)

    module = importlib.import_module("src.core.one_click_video")
    module = importlib.reload(module)

    yield module

    patch.undo()
    sys.modules.pop("src.core.one_click_video", None)


class StubProjectManager:
    """Tracks project creation attempts."""

    def __init__(self, should_succeed: bool = True):
        self.should_succeed = should_succeed
        self.calls = []

    def create_from_template(self, template_name: str, project_name: str) -> bool:
        self.calls.append((template_name, project_name))
        return self.should_succeed


class StubTextEditor:
    """Records script-to-timeline conversions."""

    def __init__(self, result=None):
        self.calls = []
        self.result = result or {
            "success": True,
            "timeline_name": "MainTimeline",
            "edit_decisions": 7,
        }

    def process_script_to_timeline(self, script_path: Path, footage_dir: Path):
        self.calls.append((script_path, footage_dir))
        return self.result


class StubShotClassifier:
    """Provides deterministic shot organization."""

    def __init__(self):
        self.called = False

    def organize_shots_by_type(self):
        self.called = True
        return {"wide": ["clip1"], "close": ["clip2"]}


class StubCaptionGenerator:
    """Captures caption generation requests."""

    def __init__(self, success: bool = True):
        self.success = success
        self.calls = []

    def generate_captions(self, language: str, preset: str):
        self.calls.append((language, preset))
        return {"success": self.success}


class StubFairlight:
    """Captures Fairlight processing invocations."""

    def __init__(self):
        self.calls = []

    def process_timeline(
        self,
        preset_name: str,
        voice_isolation: bool,
        normalize_loudness: bool,
        target_lufs: float,
    ):
        self.calls.append(
            {
                "preset": preset_name,
                "voice_isolation": voice_isolation,
                "normalize_loudness": normalize_loudness,
                "target_lufs": target_lufs,
            }
        )
        return {"success": True}


class StubColorGrading:
    """Returns successful grading metadata."""

    def __init__(self):
        self.calls = []

    def apply_cinematic_preset(self, preset: str):
        self.calls.append(preset)
        return SimpleNamespace(success=True, clips_processed=4)


class StubQualityAnalyzer:
    """Yields reproducible quality reports."""

    def __init__(self, score: float = 95.0, issues=None):
        self.score = score
        self.issues = issues or []
        self.calls = 0

    def analyze_timeline(self):
        self.calls += 1
        return SimpleNamespace(overall_score=self.score, issues=self.issues)


class StubExportManager:
    """Tracks export queue operations."""

    def __init__(self):
        self.batch_calls = []
        self.started = False

    def batch_export(self, timeline_name: str, platforms, output_dir: Path):
        self.batch_calls.append((timeline_name, list(platforms), output_dir))
        return [f"{timeline_name}-{platform}" for platform in platforms]

    def start(self):
        self.started = True


class StubReframe:
    """Creates platform-specific timeline variants."""

    def __init__(self, results=None):
        self.calls = []
        self.results = results

    def batch_reframe_for_platforms(self, platforms):
        self.calls.append(list(platforms))
        if self.results is not None:
            return self.results
        return {
            platform: SimpleNamespace(success=True, timeline_name=f"{platform}_vertical")
            for platform in platforms
        }


class FeatureBundle:
    """Holds stubbed feature modules for the orchestrator."""

    def __init__(
        self,
        *,
        project_success: bool = True,
        text_result=None,
        quality_score: float = 95.0,
        quality_issues=None,
        caption_success: bool = True,
        reframe_results=None,
    ):
        self.project_manager = StubProjectManager(project_success)
        self.text_editor = StubTextEditor(text_result)
        self.shot_classifier = StubShotClassifier()
        self.caption_gen = StubCaptionGenerator(caption_success)
        self.fairlight = StubFairlight()
        self.color_grading = StubColorGrading()
        self.quality_analyzer = StubQualityAnalyzer(quality_score, quality_issues)
        self.export_manager = StubExportManager()
        self.reframe = StubReframe(reframe_results)
        self.broll_selector = SimpleNamespace()
        self.audio_ducking = SimpleNamespace()
        self.multicam = SimpleNamespace()
        self.magic_mask = SimpleNamespace()
        self.voice_processor = SimpleNamespace()

    def inject(self, orchestrator: Any) -> None:
        orchestrator.caption_gen = self.caption_gen
        orchestrator.fairlight = self.fairlight
        orchestrator.reframe = self.reframe
        orchestrator.text_editor = self.text_editor
        orchestrator.color_grading = self.color_grading
        orchestrator.shot_classifier = self.shot_classifier
        orchestrator.broll_selector = self.broll_selector
        orchestrator.audio_ducking = self.audio_ducking
        orchestrator.export_manager = self.export_manager
        orchestrator.quality_analyzer = self.quality_analyzer
        orchestrator.project_manager = self.project_manager
        orchestrator.multicam = self.multicam
        orchestrator.magic_mask = self.magic_mask
        orchestrator.voice_processor = self.voice_processor


@pytest.fixture
def orchestrator_factory(one_click_module):
    """Provides a factory for OneClickVideo instances with stubbed dependencies."""

    def _factory(**overrides):
        bundle = FeatureBundle(**overrides)
        orchestrator = one_click_module.OneClickVideo(
            resolve_api=Mock(name="resolve"),
            component_builder=bundle.inject,
        )
        return orchestrator, bundle

    return _factory


def test_process_complete_video_happy_path(orchestrator_factory, one_click_module):
    orchestrator, bundle = orchestrator_factory()
    config = one_click_module.OneClickConfig(
        script_path=Path("/tmp/script.txt"),
        footage_dir=Path("/tmp/footage"),
        music_path=Path("/tmp/music.wav"),
        export_platforms=["youtube", "tiktok"],
        output_dir=Path("/tmp/output"),
    )

    result = orchestrator.process_complete_video(config)

    assert result.success is True
    assert bundle.project_manager.calls[0][0] == "youtube"
    assert bundle.project_manager.calls[0][1] == result.project_name
    assert bundle.text_editor.calls == [(config.script_path, config.footage_dir)]
    assert bundle.caption_gen.calls == [("English", "Netflix")]
    assert bundle.fairlight.calls[0]["target_lufs"] == -14.0
    assert bundle.shot_classifier.called is True
    assert bundle.export_manager.started is True
    assert "MainTimeline" in result.timelines_created
    assert any(name.endswith("_vertical") for name in result.timelines_created)
    assert set(result.exports.keys()) == set(result.timelines_created)
    assert result.quality_score == pytest.approx(95.0)
    assert result.stages_completed == [
        "Input Processing",
        "Intelligent Assembly",
        "Enhancement",
        "Polish",
        "Quality Control",
        "Delivery",
        "Completion",
    ]


def test_pipeline_failure_when_project_creation_fails(orchestrator_factory, one_click_module):
    orchestrator, bundle = orchestrator_factory(project_success=False)
    config = one_click_module.OneClickConfig()

    result = orchestrator.process_complete_video(config)

    assert result.success is False
    assert result.errors == ["Failed to create project"]
    assert result.stages_completed == []
    assert bundle.project_manager.calls == [("youtube", result.project_name)]
    assert bundle.export_manager.started is False


def test_quality_threshold_warning_recorded(orchestrator_factory, one_click_module):
    warning_issue = SimpleNamespace(
        severity=SimpleNamespace(value="warning"), message="Low contrast detected"
    )
    orchestrator, bundle = orchestrator_factory(quality_score=70.0, quality_issues=[warning_issue])
    config = one_click_module.OneClickConfig(
        script_path=Path("/tmp/script.txt"),
        footage_dir=Path("/tmp/footage"),
        min_quality_score=80.0,
    )

    result = orchestrator.process_complete_video(config)

    assert result.success is True
    assert result.quality_score == pytest.approx(70.0)
    assert any("Quality below minimum" in warning for warning in result.warnings)
    assert "Delivery" not in result.stages_completed  # delivery skipped without exports
    assert bundle.quality_analyzer.calls == 1


def test_delivery_skips_export_without_timelines(orchestrator_factory, one_click_module):
    orchestrator, bundle = orchestrator_factory()
    config = one_click_module.OneClickConfig(
        export_platforms=["youtube"],
        output_dir=Path("/tmp/output"),
        enable_auto_caption=False,
        enable_audio_processing=False,
        enable_color_grading=False,
    )

    result = orchestrator.process_complete_video(config)

    assert result.success is True
    assert result.timelines_created == []
    assert bundle.text_editor.calls == []
    assert bundle.reframe.calls == []
    assert bundle.export_manager.batch_calls == []
    assert bundle.export_manager.started is False
    assert "Delivery" in result.stages_completed


def test_pipeline_handles_unexpected_stage_failure(orchestrator_factory, one_click_module):
    orchestrator, bundle = orchestrator_factory()
    config = one_click_module.OneClickConfig()

    def failing_stage(*args, **kwargs):
        raise RuntimeError("stage boom")

    orchestrator._stage3_enhancement = failing_stage  # simulate runtime failure

    result = orchestrator.process_complete_video(config)

    assert result.success is False
    assert result.errors and "stage boom" in result.errors[-1]
    assert bundle.export_manager.started is False
