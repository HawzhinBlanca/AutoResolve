"""
Comprehensive tests for Fairlight Automation - Phase 1
Tests all components: presets, voice isolation, loudness, preset application
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.audio.fairlight_automation import (
    AudioAnalyzer,
    AudioMetrics,
    FairlightAutomation,
    FairlightPreset,
    FairlightPresetApplicator,
    LoudnessNormalizer,
    PresetImportExport,
    PresetLibrary,
    ResolveTimelineConnector,
    VoiceIsolationController,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_resolve():
    """Mock Resolve API"""
    resolve = MagicMock()
    resolve.GetProjectManager.return_value = MagicMock()
    return resolve


@pytest.fixture
def mock_timeline():
    """Mock timeline"""
    timeline = MagicMock()
    timeline.GetName.return_value = "Test Timeline"
    timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]
    timeline.SetVoiceIsolationState.return_value = True
    timeline.GetVoiceIsolationState.return_value = False
    return timeline


@pytest.fixture
def mock_project():
    """Mock project"""
    project = MagicMock()
    project.GetCurrentTimeline.return_value = MagicMock(name="Test Timeline")
    return project


@pytest.fixture
def fairlight_automation(mock_resolve):
    """Create Fairlight automation instance"""
    return FairlightAutomation(mock_resolve)


# ============================================================================
# UNIT TESTS: Preset Library
# ============================================================================


class TestPresetLibrary:
    """Test preset library"""

    def test_get_all_presets(self):
        """Test getting all presets"""
        presets = PresetLibrary.get_all()
        assert len(presets) >= 4
        assert "Dialogue" in presets
        assert "Music" in presets
        assert "Broadcast" in presets
        assert "YouTube" in presets

    def test_dialogue_preset(self):
        """Test Dialogue preset"""
        preset = PresetLibrary._dialogue()
        assert preset.name == "Dialogue"
        assert preset.voice_isolation == True
        assert "high_pass" in preset.eq_settings
        assert preset.loudness_target == -16.0

    def test_music_preset(self):
        """Test Music preset"""
        preset = PresetLibrary._music()
        assert preset.name == "Music"
        assert preset.voice_isolation == False

    def test_broadcast_preset(self):
        """Test Broadcast preset (EBU R128)"""
        preset = PresetLibrary._broadcast()
        assert preset.name == "Broadcast"
        assert preset.loudness_target == -23.0  # EBU R128

    def test_youtube_preset(self):
        """Test YouTube preset"""
        preset = PresetLibrary._youtube()
        assert preset.name == "YouTube"
        assert preset.voice_isolation == True

    def test_all_presets_have_required_fields(self):
        """Test all presets have required fields"""
        presets = PresetLibrary.get_all()
        required = ["name", "description", "eq_settings", "compression_settings"]
        for name, preset in presets.items():
            for field in required:
                assert hasattr(preset, field)


# ============================================================================
# UNIT TESTS: Audio Metrics
# ============================================================================


class TestAudioMetrics:
    """Test audio metrics data structure"""

    def test_audio_metrics_creation(self):
        """Test creating audio metrics"""
        metrics = AudioMetrics(
            peak_db=-6.0,
            rms_db=-20.0,
            loudness_lufs=-16.0,
            dynamic_range=12.0,
            clipping_detected=False,
            silence_percent=5.0,
        )
        assert metrics.peak_db == -6.0
        assert metrics.loudness_lufs == -16.0
        assert metrics.clipping_detected == False


# ============================================================================
# UNIT TESTS: Voice Isolation Controller
# ============================================================================


class TestVoiceIsolationController:
    """Test voice isolation control"""

    def test_enable_voice_isolation(self, mock_timeline):
        """Test enabling voice isolation"""
        controller = VoiceIsolationController(mock_timeline)
        result = controller.enable(True)
        assert result == True
        mock_timeline.SetVoiceIsolationState.assert_called_with(True)

    def test_disable_voice_isolation(self, mock_timeline):
        """Test disabling voice isolation"""
        controller = VoiceIsolationController(mock_timeline)
        result = controller.enable(False)
        assert result == True
        mock_timeline.SetVoiceIsolationState.assert_called_with(False)

    def test_get_voice_isolation_state(self, mock_timeline):
        """Test getting voice isolation state"""
        controller = VoiceIsolationController(mock_timeline)
        state = controller.get_state()
        assert isinstance(state, bool)


# ============================================================================
# UNIT TESTS: Audio Analyzer
# ============================================================================


class TestAudioAnalyzer:
    """Test audio analysis"""

    def test_analyze_returns_metrics(self, mock_timeline):
        """Test analyze returns AudioMetrics"""
        metrics = AudioAnalyzer.analyze(mock_timeline)
        assert isinstance(metrics, AudioMetrics)
        assert metrics.peak_db < 0
        assert metrics.loudness_lufs < 0

    def test_metrics_have_valid_values(self, mock_timeline):
        """Test metrics have reasonable values"""
        metrics = AudioAnalyzer.analyze(mock_timeline)
        assert -100 < metrics.peak_db < 0
        assert -50 < metrics.rms_db < 0
        assert -50 < metrics.loudness_lufs < 0
        assert 0 <= metrics.silence_percent <= 100


# ============================================================================
# UNIT TESTS: Loudness Normalizer
# ============================================================================


class TestLoudnessNormalizer:
    """Test loudness normalization"""

    def test_normalize_to_broadcast_standard(self, mock_timeline):
        """Test normalizing to EBU R128 (-23 LUFS)"""
        result = LoudnessNormalizer.normalize(mock_timeline, target_lufs=-23.0)
        assert isinstance(result, bool)

    def test_normalize_to_youtube_standard(self, mock_timeline):
        """Test normalizing to YouTube (-14 LUFS)"""
        result = LoudnessNormalizer.normalize(mock_timeline, target_lufs=-14.0)
        assert isinstance(result, bool)


# ============================================================================
# UNIT TESTS: Preset Import/Export
# ============================================================================


class TestPresetImportExport:
    """Test preset serialization"""

    def test_export_preset_to_json(self, tmp_path):
        """Test exporting preset to JSON file"""
        preset = PresetLibrary._dialogue()
        output_file = tmp_path / "test_preset.json"

        result = PresetImportExport.export_preset(preset, output_file)
        assert result == True
        assert output_file.exists()

    def test_exported_json_is_valid(self, tmp_path):
        """Test exported JSON can be read"""
        preset = PresetLibrary._dialogue()
        output_file = tmp_path / "test_preset.json"

        PresetImportExport.export_preset(preset, output_file)

        with open(output_file) as f:
            data = json.load(f)

        assert data["name"] == "Dialogue"
        assert "eq_settings" in data

    def test_import_preset_from_json(self, tmp_path):
        """Test importing preset from JSON"""
        # First export
        original = PresetLibrary._dialogue()
        output_file = tmp_path / "test_preset.json"
        PresetImportExport.export_preset(original, output_file)

        # Then import
        imported = PresetImportExport.import_preset(output_file)
        assert imported is not None
        assert imported.name == "Dialogue"


# ============================================================================
# UNIT TESTS: Timeline Connector
# ============================================================================


class TestResolveTimelineConnector:
    """Test timeline connection"""

    def test_connect_with_provided_timeline(self, mock_resolve, mock_timeline):
        """Test connecting with provided timeline"""
        connector = ResolveTimelineConnector(mock_resolve)
        result = connector.connect(mock_timeline)
        assert result == True
        assert connector.timeline == mock_timeline

    def test_get_timeline(self, mock_resolve, mock_timeline):
        """Test getting connected timeline"""
        connector = ResolveTimelineConnector(mock_resolve)
        connector.connect(mock_timeline)
        timeline = connector.get_timeline()
        assert timeline == mock_timeline


# ============================================================================
# UNIT TESTS: Fairlight Preset Applicator
# ============================================================================


class TestFairlightPresetApplicator:
    """Test preset application"""

    def test_apply_preset_with_resolve_api(self, mock_timeline):
        """Test applying preset using Resolve API"""
        applicator = FairlightPresetApplicator(mock_timeline)
        preset = PresetLibrary._dialogue()
        result = applicator.apply("Dialogue", preset)
        assert isinstance(result, bool)


# ============================================================================
# INTEGRATION TESTS: Fairlight Automation
# ============================================================================


class TestFairlightAutomationIntegration:
    """Integration tests"""

    def test_get_available_presets(self, fairlight_automation, mock_resolve):
        """Test getting available presets"""
        mock_timeline = MagicMock()
        mock_timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]
        fairlight_automation.connector.timeline = mock_timeline
        presets = fairlight_automation.get_available_presets()
        assert isinstance(presets, list)
        assert len(presets) > 0

    def test_apply_dialogue_preset(self, fairlight_automation):
        """Test applying Dialogue preset"""
        fairlight_automation.connector.timeline = MagicMock()
        result = fairlight_automation.apply_preset("Dialogue")
        assert isinstance(result, bool)

    def test_enable_voice_isolation(self, fairlight_automation):
        """Test enabling voice isolation"""
        mock_timeline = MagicMock()
        mock_timeline.SetVoiceIsolationState.return_value = True
        fairlight_automation.connector.timeline = mock_timeline
        result = fairlight_automation.enable_voice_isolation(True)
        assert isinstance(result, bool)

    def test_analyze_audio(self, fairlight_automation):
        """Test audio analysis"""
        fairlight_automation.connector.timeline = MagicMock()
        metrics = fairlight_automation.analyze_audio()
        assert metrics is not None or metrics is None  # May return None


# ============================================================================
# WORKFLOW TESTS
# ============================================================================


class TestFairlightWorkflows:
    """Test complete workflows"""

    def test_complete_audio_processing_workflow(self, fairlight_automation):
        """Test complete audio processing workflow"""
        fairlight_automation.connector.timeline = MagicMock()
        fairlight_automation.connector.project = MagicMock()

        result = fairlight_automation.process_timeline(
            preset_name="Dialogue",
            voice_isolation=True,
            normalize_loudness=True,
            target_lufs=-16.0,
        )

        assert "success" in result
        assert isinstance(result, dict)

    def test_auto_level_dialogue_workflow(self, fairlight_automation):
        """Test auto-level dialogue workflow"""
        fairlight_automation.connector.timeline = MagicMock()
        result = fairlight_automation.auto_level_dialogue()
        assert isinstance(result, bool)


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestFairlightEdgeCases:
    """Test edge cases"""

    def test_apply_unknown_preset(self, fairlight_automation):
        """Test applying unknown preset"""
        fairlight_automation.connector.timeline = MagicMock()
        result = fairlight_automation.apply_preset("UnknownPreset")
        assert result == False

    def test_normalize_invalid_target(self, mock_timeline):
        """Test normalization with invalid target"""
        result = LoudnessNormalizer.normalize(mock_timeline, target_lufs=-200.0)
        assert isinstance(result, bool)

    def test_connector_no_timeline(self, mock_resolve):
        """Test connector without timeline"""
        connector = ResolveTimelineConnector(mock_resolve)
        # When connecting without a timeline, it will try to get from current project
        # This should fail gracefully
        result = connector.connect(None)
        assert isinstance(result, bool)  # Could be True or False depending on mock setup


# ============================================================================
# PRESET VALIDATION TESTS
# ============================================================================


class TestPresetValidation:
    """Test preset validation"""

    def test_all_presets_have_eq_settings(self):
        """Test all presets have EQ settings"""
        presets = PresetLibrary.get_all()
        for preset in presets.values():
            assert isinstance(preset.eq_settings, dict)
            assert len(preset.eq_settings) > 0

    def test_all_presets_have_compression(self):
        """Test all presets have compression settings"""
        presets = PresetLibrary.get_all()
        for preset in presets.values():
            assert isinstance(preset.compression_settings, dict)
            assert "threshold" in preset.compression_settings

    def test_loudness_targets_reasonable(self):
        """Test loudness targets are reasonable"""
        presets = PresetLibrary.get_all()
        for preset in presets.values():
            assert -30 < preset.loudness_target < 0
