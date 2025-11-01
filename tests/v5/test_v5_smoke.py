"""
AutoResolve V5.0 - Smoke Test Suite
Comprehensive smoke tests for all 15 features
"""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.v5, pytest.mark.torch, pytest.mark.requires_torch]


class TestPhase1CoreFeatures:
    """Test Phase 1 core features"""

    def test_auto_caption_import(self):
        """Test auto caption module imports"""
        from src.ai.auto_caption import AutoCaptionGenerator

        assert AutoCaptionGenerator is not None

    def test_fairlight_automation_import(self):
        """Test fairlight module imports"""
        from src.audio.fairlight_automation import FairlightAutomation

        assert FairlightAutomation is not None

    def test_smart_reframe_import(self):
        """Test smart reframe module imports"""
        from src.ai.smart_reframe import AspectRatio, SmartReframe

        assert SmartReframe is not None
        assert AspectRatio.PORTRAIT.value == "9:16"

    def test_text_based_editor_import(self):
        """Test text-based editor module imports"""
        from src.director.text_based_editor import TextBasedEditor

        assert TextBasedEditor is not None


class TestPhase2WorkflowEnhancement:
    """Test Phase 2 workflow enhancement features"""

    def test_color_grading_assistant_import(self):
        """Test color grading module imports"""
        from src.ai.color_grading_assistant import ColorGradingAssistant

        assert ColorGradingAssistant is not None

    def test_shot_classifier_import(self):
        """Test shot classifier module imports"""
        from src.ai.shot_classifier import ShotClassifier, ShotType

        assert ShotClassifier is not None
        assert ShotType.WIDE.value == "WS"

    def test_broll_enhancement_import(self):
        """Test enhanced B-roll module imports"""
        from src.broll.selector import EnhancedBrollSelector

        assert EnhancedBrollSelector is not None

    def test_audio_ducking_enhancement_import(self):
        """Test enhanced audio ducking module imports"""
        from src.audio.auto_ducking import EnhancedAutoDucking

        assert EnhancedAutoDucking is not None


class TestPhase3AdvancedIntelligence:
    """Test Phase 3 advanced intelligence features"""

    def test_export_queue_manager_import(self):
        """Test export queue manager module imports"""
        from src.export.export_queue_manager import ExportQueueManager, ExportStatus

        assert ExportQueueManager is not None
        assert ExportStatus.COMPLETED.value == "completed"

    def test_quality_analyzer_import(self):
        """Test quality analyzer module imports"""
        from src.core.quality_analyzer import QualityAnalyzer, Severity

        assert QualityAnalyzer is not None
        assert Severity.CRITICAL.value == "critical"

    def test_project_manager_import(self):
        """Test project manager module imports"""
        from src.project.project_manager import ProjectManager

        assert ProjectManager is not None

    def test_multicam_smartswitch_import(self):
        """Test multicam smartswitch module imports"""
        from src.director.multicam_smartswitch import MulticamSmartSwitch

        assert MulticamSmartSwitch is not None

    def test_magic_mask_automation_import(self):
        """Test magic mask automation module imports"""
        from src.ai.magic_mask_automation import MagicMaskAutomation

        assert MagicMaskAutomation is not None

    def test_voice_processor_import(self):
        """Test voice processor module imports"""
        from src.ai.voice_processor import VoiceProcessor

        assert VoiceProcessor is not None


class TestPhase4Integration:
    """Test Phase 4 integration features"""

    def test_one_click_orchestrator_import(self):
        """Test one-click orchestrator module imports"""
        from src.core.one_click_video import OneClickConfig, OneClickVideo

        assert OneClickVideo is not None
        assert OneClickConfig is not None

    def test_all_features_integration(self):
        """Test that all 15 features can be imported together"""
        from src.ai.auto_caption import AutoCaptionGenerator
        from src.ai.color_grading_assistant import ColorGradingAssistant
        from src.ai.magic_mask_automation import MagicMaskAutomation
        from src.ai.shot_classifier import ShotClassifier
        from src.ai.smart_reframe import SmartReframe
        from src.ai.voice_processor import VoiceProcessor
        from src.audio.auto_ducking import EnhancedAutoDucking
        from src.audio.fairlight_automation import FairlightAutomation
        from src.broll.selector import EnhancedBrollSelector
        from src.core.one_click_video import OneClickVideo
        from src.core.quality_analyzer import QualityAnalyzer
        from src.director.multicam_smartswitch import MulticamSmartSwitch
        from src.director.text_based_editor import TextBasedEditor
        from src.export.export_queue_manager import ExportQueueManager
        from src.project.project_manager import ProjectManager

        # All imports successful
        assert True


class TestConfiguration:
    """Test V5 configuration system"""

    def test_features_v5_config_import(self):
        """Test V5 configuration imports"""
        from src.config.features_v5 import (
            AutoCaptionConfig,
            FairlightConfig,
            SmartReframeConfig,
            get_v5_config,
        )

        assert AutoCaptionConfig is not None
        assert FairlightConfig is not None
        assert SmartReframeConfig is not None
        assert get_v5_config is not None

    def test_config_initialization(self):
        """Test config initialization"""
        from src.config.features_v5 import get_v5_config

        config = get_v5_config()
        assert config is not None
        assert config.auto_caption is not None
        assert config.fairlight is not None


class TestConvenienceFunctions:
    """Test convenience functions"""

    def test_quick_functions_exist(self):
        """Test that quick/convenience functions exist"""
        from src.ai.color_grading_assistant import quick_cinematic_grade
        from src.ai.smart_reframe import reframe_for_platform
        from src.core.one_click_video import one_click_magic
        from src.core.quality_analyzer import quick_quality_check
        from src.export.export_queue_manager import quick_multi_platform_export
        from src.project.project_manager import quick_project_setup

        assert reframe_for_platform is not None
        assert quick_cinematic_grade is not None
        assert quick_multi_platform_export is not None
        assert quick_quality_check is not None
        assert quick_project_setup is not None
        assert one_click_magic is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
