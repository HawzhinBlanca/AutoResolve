import asyncio
from types import SimpleNamespace

import pytest

from src.backend.pipeline import PipelineManager


def test_pipeline_process_video_uses_dependencies(monkeypatch):
    """PipelineManager should orchestrate dependencies and emit progress updates."""

    broadcasts = []

    async def fake_broadcast(payload):
        broadcasts.append(payload)

    state = SimpleNamespace(tasks={"task_test": {"progress": 0.0}}, progress_rev=0)

    async def fake_remove(video_path):
        return {
            "keep_windows": [{"start": 0.0, "end": 1.0}],
            "silence_segments": [],
            "total_duration": 1.0,
            "speech_duration": 1.0,
            "silence_duration": 0.0,
            "processing_time": 0.01,
        }

    def fake_director(video_path):
        return {"scenes": [[0.0, 1.0]]}

    def fake_broll(video_path, transcript_data=None, output_path=None):
        return ({"selections": []}, {"processing_time_s": 0.05})

    def fake_timeline(keep, scenes, selections):
        return [
            {
                "id": "clip-1",
                "start": 0.0,
                "end": 1.0,
                "duration": 1.0,
                "track": "V1",
            }
        ]

    manager = PipelineManager(
        state,
        fake_broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=fake_remove),
        director_fn=fake_director,
        broll_selector=SimpleNamespace(select_broll=fake_broll),
    )

    monkeypatch.setattr(manager, "_generate_timeline", fake_timeline)
    monkeypatch.setattr(manager, "_probe_duration", lambda _: 2.0)

    result = asyncio.run(manager.process_video("video.mp4", "task_test"))

    assert result["timeline_clips"] == 1
    assert result["performance"]["realtime_factor"] >= 1
    assert state.progress_rev > 0
    assert broadcasts, "Expected broadcast updates during pipeline run"


def test_pipeline_honours_cancellation(monkeypatch):
    broadcasts = []

    async def fake_broadcast(payload):
        broadcasts.append(payload)

    state = SimpleNamespace(
        tasks={"task_cancel": {"progress": 0.0, "cancel_requested": False}}, progress_rev=0
    )

    async def fake_remove(video_path):
        # Mark cancellation once the first stage completes
        state.tasks["task_cancel"]["cancel_requested"] = True
        return {
            "keep_windows": [{"start": 0.0, "end": 1.0}],
            "silence_segments": [],
            "total_duration": 1.0,
            "speech_duration": 1.0,
            "silence_duration": 0.0,
            "processing_time": 0.01,
        }

    def fake_director(video_path):
        pytest.fail("Director analysis should not run after cancellation")

    manager = PipelineManager(
        state,
        fake_broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=fake_remove),
        director_fn=fake_director,
        broll_selector=SimpleNamespace(
            select_broll=lambda *args, **kwargs: ({"selections": []}, {})
        ),
    )

    monkeypatch.setattr(manager, "_generate_timeline", lambda *_, **__: [])
    monkeypatch.setattr(manager, "_probe_duration", lambda _: 2.0)

    with pytest.raises(RuntimeError, match="cancelled"):
        asyncio.run(manager.process_video("video.mp4", "task_cancel"))

    assert any(item.get("type") == "progress" for item in broadcasts)
