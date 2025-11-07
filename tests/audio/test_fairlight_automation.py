"""Unit tests for src/audio/fairlight_automation.py covering preset workflows."""

import json
from pathlib import Path

import pytest

from src.audio.fairlight_automation import (
    FairlightPresetApplicator,
    PresetImportExport,
    PresetLibrary,
)


def test_preset_library_contains_core_presets():
    presets = PresetLibrary.get_all()

    assert {"Dialogue", "Music", "Broadcast", "YouTube"}.issubset(presets.keys())
    dialogue = presets["Dialogue"]
    assert dialogue.voice_isolation is True
    assert dialogue.compression_settings["ratio"] == pytest.approx(3.0)


def test_preset_applicator_manual_fallback():
    class StubTimeline:
        def __init__(self):
            self.applied = []
            self.voice_states = []

        def ApplyFairlightPresetToCurrentTimeline(self, preset_name: str) -> bool:
            self.applied.append(preset_name)
            return False  # force manual fallback

        def SetVoiceIsolationState(self, enabled: bool) -> bool:
            self.voice_states.append(enabled)
            return True

    timeline = StubTimeline()
    applicator = FairlightPresetApplicator(timeline)
    preset = PresetLibrary.get_all()["Dialogue"]

    assert applicator.apply("Dialogue", preset) is True
    assert timeline.voice_states[-1] is True
    assert timeline.applied == ["Dialogue"]


def test_preset_export_and_import_roundtrip(tmp_path: Path):
    preset = PresetLibrary.get_all()["YouTube"]
    output = tmp_path / "youtube.json"

    assert PresetImportExport.export_preset(preset, output) is True
    exported = json.loads(output.read_text())
    assert exported["name"] == "YouTube"
    assert exported["compression_settings"]["threshold"] == -16

    imported = PresetImportExport.import_preset(output)
    assert imported is not None
    assert imported.name == preset.name
    assert imported.loudness_target == pytest.approx(-14.0)
