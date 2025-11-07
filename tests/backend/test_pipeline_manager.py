import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

from src.backend.pipeline import PipelineManager
from src.backend.pipeline import manager as pipeline_manager


class StubTaskStore:
    def __init__(self):
        self._store = {}
        self.history = []

    async def create(self, task_id, payload):
        record = dict(payload)
        self._store[task_id] = record
        self.history.append((task_id, dict(record)))
        return record

    async def update(self, task_id, **payload):
        record = self._store.setdefault(task_id, {})
        record.update(payload)
        snapshot = dict(record)
        self.history.append((task_id, snapshot))
        return snapshot

    async def get(self, task_id):
        return self._store.get(task_id)


def test_pipeline_process_video_uses_dependencies(monkeypatch):
    """PipelineManager should orchestrate dependencies and emit progress updates."""

    broadcasts = []

    async def fake_broadcast(payload):
        broadcasts.append(payload)

    task_store = StubTaskStore()
    asyncio.run(task_store.create("task_test", {"progress": 0.0, "status": "processing"}))
    state = SimpleNamespace(tasks=task_store, progress_rev=0)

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

    task_store = StubTaskStore()
    asyncio.run(
        task_store.create(
            "task_cancel", {"progress": 0.0, "cancel_requested": False, "status": "processing"}
        )
    )
    state = SimpleNamespace(tasks=task_store, progress_rev=0)

    async def fake_remove(video_path):
        # Mark cancellation once the first stage completes
        await state.tasks.update("task_cancel", cancel_requested=True)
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


def test_pipeline_progress_sequence(monkeypatch):
    """Verify that progress updates flow through each stage in order."""
    broadcasts = []

    async def fake_broadcast(payload):
        broadcasts.append(payload)

    task_store = StubTaskStore()
    asyncio.run(task_store.create("task_progress", {"progress": 0.0, "status": "processing"}))
    state = SimpleNamespace(tasks=task_store, progress_rev=0)

    silence_data = {
        "keep_windows": [{"start": 0.0, "end": 1.5}],
        "silence_segments": [],
        "total_duration": 1.5,
        "speech_duration": 1.5,
        "silence_duration": 0.0,
        "processing_time": 0.02,
    }

    def fake_director(video_path):
        return {"scenes": [[0.0, 0.5], [0.5, 1.5]]}

    def fake_broll(video_path, transcript_data=None, output_path=None):
        return (
            {
                "selections": [
                    {
                        "selected_clip": {"id": "clip-1", "duration": 0.4},
                        "main_segment_time": [0.0, 0.4],
                    }
                ]
            },
            {"processing_time_s": 0.03},
        )

    async def fake_remove(_: str):
        return silence_data

    manager = PipelineManager(
        state,
        fake_broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=fake_remove),
        director_fn=fake_director,
        broll_selector=SimpleNamespace(select_broll=fake_broll),
    )

    monkeypatch.setattr(manager, "_probe_duration", lambda _: 3.0)
    monkeypatch.setattr(manager, "_generate_timeline", lambda *args, **kwargs: [{"id": "clip-1"}])

    async def immediate(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(manager, "_run_cpu_task", immediate)

    result = asyncio.run(manager.process_video("video.mp4", "task_progress"))

    messages = [snapshot["message"] for _, snapshot in task_store.history if "message" in snapshot]
    assert messages[-10:] == [
        "Detecting silence & building keep windows...",
        "Silence detection complete",
        "Analyzing scenes...",
        "Scene analysis complete",
        "Selecting B-roll...",
        "B-roll selection complete",
        "Generating timeline...",
        "Timeline generation complete",
        "Finalizing...",
        "Complete!",
    ]
    assert task_store._store["task_progress"]["progress"] == pytest.approx(1.0)
    assert result["timeline_clips"] == 1
    assert broadcasts[-1]["message"] == "Complete!"


def test_pipeline_failure_rolls_back_progress(monkeypatch):
    """Ensure failures leave progress at the stage boundary and propagate errors."""
    broadcasts = []

    async def fake_broadcast(payload):
        broadcasts.append(payload)

    task_store = StubTaskStore()
    asyncio.run(task_store.create("task_fail", {"progress": 0.0, "status": "processing"}))
    state = SimpleNamespace(tasks=task_store, progress_rev=0)

    silence_data = {
        "keep_windows": [{"start": 0.0, "end": 1.0}],
        "silence_segments": [],
        "total_duration": 1.0,
        "speech_duration": 1.0,
        "silence_duration": 0.0,
        "processing_time": 0.02,
    }

    def failing_broll(*args, **kwargs):
        raise RuntimeError("b-roll failure")

    async def fake_remove(_: str):
        return silence_data

    manager = PipelineManager(
        state,
        fake_broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=fake_remove),
        director_fn=lambda _: {"scenes": [[0.0, 1.0]]},
        broll_selector=SimpleNamespace(select_broll=failing_broll),
    )

    monkeypatch.setattr(manager, "_probe_duration", lambda _: 2.0)
    monkeypatch.setattr(manager, "_generate_timeline", lambda *args, **kwargs: [])

    async def immediate(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(manager, "_run_cpu_task", immediate)

    with pytest.raises(RuntimeError, match="b-roll failure"):
        asyncio.run(manager.process_video("video.mp4", "task_fail"))

    messages = [snapshot["message"] for _, snapshot in task_store.history if "message" in snapshot]
    assert messages[-1] == "Selecting B-roll..."
    assert all("Timeline" not in message for message in messages)
    assert task_store._store["task_fail"]["progress"] == pytest.approx(0.6, rel=0.05)
    assert state.progress_rev == len(messages)


def test_progress_tracker_weighted_updates():
    tracker = pipeline_manager.ProgressTracker(total_duration=120.0, task_id="task-1")

    # First stage: 30% weight, half complete
    progress = tracker.update_stage("silence_detection", 0.5)
    assert progress == pytest.approx(0.15)

    # Switch to director analysis (should reset base progress)
    progress = tracker.update_stage("director_analysis", 0.2)
    assert progress == pytest.approx(0.36)

    # Unknown stage returns 0 without raising
    assert tracker.update_stage("unknown_stage", 0.3) == 0.0


def test_get_cpu_pool_respects_env(monkeypatch):
    created = []

    class DummyExecutor:
        def __init__(self, max_workers):
            self.max_workers = max_workers
            created.append(self)

        def shutdown(self, wait=False):
            created.append(("shutdown", wait))

    registered = {}

    monkeypatch.setenv("PIPELINE_CPU_WORKERS", "7")
    monkeypatch.setattr(pipeline_manager, "_CPU_POOL", None, raising=False)
    monkeypatch.setattr(pipeline_manager, "ThreadPoolExecutor", DummyExecutor)
    monkeypatch.setattr(
        pipeline_manager.atexit,
        "register",
        lambda func, wait=False: registered.setdefault("callback", func),
    )

    pool = pipeline_manager._get_cpu_pool()
    assert isinstance(pool, DummyExecutor)
    assert pool.max_workers == 7
    assert pipeline_manager._get_cpu_pool() is pool  # singleton reuse
    assert registered["callback"].__self__ is pool
    assert registered["callback"].__func__ is DummyExecutor.shutdown


def test_ensure_dir_respects_environment(monkeypatch, tmp_path):
    """_ensure_dir should honour explicit env overrides and create directories."""
    target_dir = tmp_path / "custom-exports"
    monkeypatch.setenv("AUTORESOLVE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_EXPORT_DIR", str(target_dir))

    result = PipelineManager._ensure_dir("PIPELINE_EXPORT_DIR", "exports")

    assert result.resolve() == target_dir.resolve()
    assert target_dir.exists()


def test_update_progress_updates_state_and_broadcast(monkeypatch, tmp_path):
    """Progress updates should persist task state and notify the broadcaster."""
    task_updates: list[tuple[str, dict]] = []
    broadcasts: list[dict] = []

    class TaskStore:
        async def update(self, task_id, **payload):
            task_updates.append((task_id, payload))

    async def broadcast(payload):
        broadcasts.append(payload)

    state = SimpleNamespace(tasks=TaskStore(), progress_rev=0)

    monkeypatch.setenv("AUTORESOLVE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path / "exports"))

    async def noop_async(*_args, **_kwargs):
        return {}

    manager = PipelineManager(
        state,
        broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=noop_async),
        director_fn=lambda *_: {},
        broll_selector=SimpleNamespace(select_broll=lambda *_: ({}, {})),
    )

    asyncio.run(manager._update_progress(0.42, "task-123", "Testing stage"))

    assert state.progress_rev == 1
    assert task_updates and task_updates[0][0] == "task-123"
    assert task_updates[0][1]["progress"] == pytest.approx(0.42)
    assert task_updates[0][1]["message"] == "Testing stage"
    assert broadcasts and broadcasts[0]["message"] == "Testing stage"


def test_update_progress_propagates_broadcast_errors(monkeypatch, tmp_path):
    """Broadcast failures should bubble up while preserving state updates."""
    task_updates: list[tuple[str, dict]] = []

    class TaskStore:
        async def update(self, task_id, **payload):
            task_updates.append((task_id, payload))

    async def failing_broadcast(_payload):
        raise RuntimeError("broadcast-failure")

    state = SimpleNamespace(tasks=TaskStore(), progress_rev=0)

    monkeypatch.setenv("AUTORESOLVE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path / "exports"))

    async def noop_async(*_args, **_kwargs):
        return {}

    manager = PipelineManager(
        state,
        failing_broadcast,
        silence_remover=SimpleNamespace(remove_silence_async=noop_async),
        director_fn=lambda *_: {},
        broll_selector=SimpleNamespace(select_broll=lambda *_: ({}, {})),
    )

    with pytest.raises(RuntimeError, match="broadcast-failure"):
        asyncio.run(manager._update_progress(0.5, "task-err", "Stage update"))

    assert state.progress_rev == 1
    assert task_updates and task_updates[0][0] == "task-err"


def _make_pipeline_manager(monkeypatch):
    async def _noop_async(*args, **kwargs):
        return {}

    state = SimpleNamespace(tasks=SimpleNamespace(), progress_rev=0)

    manager = PipelineManager(
        state,
        lambda payload: None,
        silence_remover=SimpleNamespace(remove_silence_async=_noop_async),
        director_fn=lambda *_: {},
        broll_selector=SimpleNamespace(select_broll=lambda *_: ({}, {})),
    )
    return manager


def test_probe_duration_parses_success(monkeypatch):
    manager = _make_pipeline_manager(monkeypatch)

    monkeypatch.setattr(
        "src.security.backend_security.CommandInjectionPrevention.sanitize_path_for_command",
        lambda path: str(path),
    )
    monkeypatch.setattr(
        "src.security.backend_security.CommandInjectionPrevention.validate_command_args",
        lambda args: True,
    )

    class Result:
        returncode = 0
        stdout = json.dumps({"format": {"duration": "3.5"}})

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: Result)

    duration = manager._probe_duration("video.mp4")
    assert duration == pytest.approx(3.5)


def test_probe_duration_handles_errors(monkeypatch):
    manager = _make_pipeline_manager(monkeypatch)

    monkeypatch.setattr(
        "src.security.backend_security.CommandInjectionPrevention.sanitize_path_for_command",
        lambda path: (_ for _ in ()).throw(ValueError("bad path")),
    )

    duration = manager._probe_duration("video.mp4")
    assert duration == 0.0


def test_pipeline_manager_uses_default_dependencies(monkeypatch):
    """Ensure __init__ lazily loads heavy dependencies when not provided."""

    class DummySilenceRemover:
        async def remove_silence_async(self, video_path):
            return {
                "keep_windows": [],
                "total_duration": 0.0,
                "speech_duration": 0.0,
                "silence_duration": 0.0,
                "processing_time": 0.0,
            }

    def dummy_director(video_path):
        return {"scenes": []}

    class DummyBrollSelector:
        def select_broll(self, *args, **kwargs):
            return ({"selections": []}, {})

    silence_module = types.ModuleType("src.ops.silence")
    silence_module.SilenceRemover = DummySilenceRemover
    director_module = types.ModuleType("src.director.creative_director")
    director_module.analyze_video = dummy_director
    broll_module = types.ModuleType("src.broll.selector")
    broll_module.BrollSelector = DummyBrollSelector

    monkeypatch.setitem(sys.modules, "src.ops.silence", silence_module)
    monkeypatch.setitem(sys.modules, "src.director.creative_director", director_module)
    monkeypatch.setitem(sys.modules, "src.broll.selector", broll_module)

    state = SimpleNamespace(tasks=SimpleNamespace())
    manager = PipelineManager(state, lambda payload: None)

    assert isinstance(manager.silence_remover, DummySilenceRemover)
    assert manager.analyze_director is dummy_director
    assert isinstance(manager.broll_selector, DummyBrollSelector)
