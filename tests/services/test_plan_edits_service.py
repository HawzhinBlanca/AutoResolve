import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.planning_service import PlanEditsService, PlanningError


@pytest.mark.asyncio
async def test_plan_edits_service_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    video_path = tmp_path / "video.mp4"
    video_path.write_text("stub video")

    service = PlanEditsService()

    async def fake_run_subprocess(cmd, *, timeout, check):
        if "ffprobe" in cmd[0]:
            return SimpleNamespace(
                stdout=json.dumps({"format": {"duration": "60.0"}}), stderr="", returncode=0
            )
        if "silencedetect" in "".join(cmd):
            output = "silence_start: 1.0\nsilence_end: 2.0"
            return SimpleNamespace(stdout="", stderr=output, returncode=0)
        if "showinfo" in "".join(cmd):
            output = "pts_time:3.0\npts_time:5.0"
            return SimpleNamespace(stdout="", stderr=output, returncode=0)
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(service, "_run_subprocess", fake_run_subprocess)

    result = await service.plan_edits(video_path)

    assert result.edits, "Expected at least one edit suggestion"
    assert result.features and len(result.features) == 5
    assert result.weights


@pytest.mark.asyncio
async def test_plan_edits_service_missing_media(tmp_path: Path) -> None:
    service = PlanEditsService()
    with pytest.raises(PlanningError) as exc_info:
        await service.plan_edits(tmp_path / "missing.mp4")

    assert exc_info.value.status_code == 400
