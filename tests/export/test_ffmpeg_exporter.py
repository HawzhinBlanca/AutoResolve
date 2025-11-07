from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.export.ffmpeg_exporter import FFmpegExporter


class _FakeProcess:
    def __init__(self, output_path: Path):
        self._output_path = output_path
        self.returncode = 0

    def communicate(self) -> tuple[str, str]:
        self._output_path.write_bytes(b"fake mp4 data")
        return ("", "")


@pytest.mark.unit
def test_export_timeline_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exporter returns success when FFmpeg invocation reports status 0."""

    source_clip = tmp_path / "clip.mp4"
    source_clip.write_bytes(b"source")

    exporter = FFmpegExporter()
    output_path = tmp_path / "output.mp4"

    def fake_popen(cmd: List[str], **_: Any) -> _FakeProcess:
        # Last argument is the output path in the generated command.
        return _FakeProcess(Path(cmd[-1]))

    monkeypatch.setattr("subprocess.Popen", fake_popen)

    result = exporter.export_timeline_to_mp4(
        [{"source_path": str(source_clip), "start_time": 0, "duration": 1}],
        str(output_path),
    )

    assert result["status"] == "success"
    assert output_path.exists()
    assert result["clips_exported"] == 1


@pytest.mark.unit
def test_export_timeline_no_valid_clips(tmp_path: Path) -> None:
    """Exporter surfaces an error when clip paths are missing."""

    exporter = FFmpegExporter()
    result = exporter.export_timeline_to_mp4(
        [{"source_path": str(tmp_path / "missing.mp4")}],
        str(tmp_path / "out.mp4"),
    )

    assert result["status"] == "error"
    assert "No valid clips" in result["error"]
