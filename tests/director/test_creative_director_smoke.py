import json
from pathlib import Path
from typing import Any, Dict

import pytest

from src.director import creative_director as cd


class _DummyContainer:
    """Minimal stand-in for av.open context manager."""

    def __init__(self, duration_us: int = 5_000_000):
        self.duration = duration_us

    def __enter__(self) -> "_DummyContainer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


@pytest.mark.unit
def test_analyze_video_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Smoke test that exercises orchestration without hitting heavy dependencies."""

    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"stub video content")

    # Patch heavy dependencies with lightweight stubs.
    monkeypatch.setattr(cd.av, "open", lambda _path: _DummyContainer())
    monkeypatch.setattr(cd, "detect_story_beats", lambda *args, **kwargs: {"beats": [1.0, 2.5]})
    monkeypatch.setattr(
        cd, "analyze_tension", lambda *args, **kwargs: {"tension_peaks": [(1.0, 0.9)]}
    )
    monkeypatch.setattr(
        cd, "detect_pace", lambda *args, **kwargs: {"peaks": [0.5, 1.5], "beat_times": [0.5, 1.0]}
    )
    monkeypatch.setattr(
        cd, "detect_shot_boundaries", lambda *args, **kwargs: {"cuts": [0.75, 1.25]}
    )
    monkeypatch.setattr(cd, "track_saliency", lambda *args, **kwargs: {"peaks": [(0.8, 0.95)]})
    monkeypatch.setattr(cd, "emit_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(cd, "rss_gb", lambda: 1.23)

    # Ensure artifacts are written under a temp directory.
    monkeypatch.chdir(tmp_path)

    result = cd.analyze_video(
        str(video_path), modules=["narrative", "emotion", "rhythm", "continuity", "emphasis"]
    )

    assert result["narrative"]["beats"] == [1.0, 2.5]
    assert result["emotion"]["tension_peaks"][0][0] == pytest.approx(1.0)
    assert result["continuity"]["cuts"]
    assert result["_metadata"]["modules_run"] == [
        "narrative",
        "emotion",
        "rhythm",
        "continuity",
        "emphasis",
    ]

    artifacts_file = Path("artifacts/director_results.json")
    assert artifacts_file.exists()

    payload: Dict[str, Any] = json.loads(artifacts_file.read_text())
    assert payload["_metadata"]["total_elapsed_s"] >= 0
    assert payload["_metadata"]["peak_rss_gb"] == pytest.approx(1.23)


@pytest.mark.unit
def test_make_creative_decisions_merges_results() -> None:
    """Ensure decision synthesis produces merged timeline instructions."""

    decisions = cd.make_creative_decisions(
        {
            "emotion": {"tension_peaks": [(1.0, 0.8), (1.3, 0.6)]},
            "rhythm": {"beat_times": [0.0, 0.6, 1.8], "tempo": 90},
            "continuity": {"cuts": [0.75]},
            "emphasis": {"peaks": [(0.8, 0.95)]},
        }
    )

    # We expect multiple actions merged and sorted by time.
    assert decisions
    assert decisions[0]["time"] <= decisions[-1]["time"]
    action_types = {d["action"] for d in decisions}
    assert {"emphasis", "beat_cut", "scene_transition", "zoom_in"}.issubset(action_types)
