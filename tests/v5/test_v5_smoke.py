"""
AutoResolve V5.0 - Smoke Test Suite
Comprehensive smoke tests for all 15 features
"""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.v5, pytest.mark.torch, pytest.mark.requires_torch]


class TestPhase1CoreFeatures:
    """Test Phase 1 core features"""

    def test_auto_caption_functionality(self):
        """Test auto caption module initialization and basic functionality"""
        from src.ai.auto_caption import AutoCaptionGenerator, LanguageRepository

        # Test class can be instantiated
        generator = AutoCaptionGenerator()
        assert generator is not None

        # Test language repository functionality
        assert LanguageRepository.is_supported("English") is True
        assert LanguageRepository.is_supported("Invalid") is False
        assert LanguageRepository.get_code("English") == "en"
        assert len(LanguageRepository.get_all()) > 0

    def test_fairlight_automation_functionality(self):
        """Test fairlight module initialization and preset access"""
        from src.audio.fairlight_automation import FairlightAutomation, PresetLibrary

        # Test class can be instantiated
        automation = FairlightAutomation(resolve=None)  # None for testing
        assert automation is not None

        # Test preset library functionality
        presets = PresetLibrary.get_all()
        assert len(presets) > 0
        assert "Dialogue" in presets
        assert presets["Dialogue"].name == "Dialogue"
        assert presets["Dialogue"].voice_isolation is True

    def test_smart_reframe_functionality(self):
        """Test smart reframe module initialization and aspect ratio handling"""
        from src.ai.smart_reframe import AspectRatio, AspectRatioConfig, SmartReframe

        # Test class can be instantiated
        reframe = SmartReframe(resolve=None)  # None for testing
        assert reframe is not None

        # Test aspect ratio enum values
        assert AspectRatio.PORTRAIT.value == "9:16"
        assert AspectRatio.LANDSCAPE.value == "16:9"
        assert AspectRatio.SQUARE.value == "1:1"

        # Test aspect ratio configuration
        config = AspectRatioConfig.get(AspectRatio.PORTRAIT)
        assert config["width"] == 1080
        assert config["height"] == 1920
        width, height = AspectRatioConfig.get_dimensions(AspectRatio.LANDSCAPE)
        assert width == 1920
        assert height == 1080

    def test_text_based_editor_functionality(self):
        """Test text-based editor module initialization and script parsing"""
        from src.director.text_based_editor import ScriptParser, TextBasedEditor

        # Test class can be instantiated
        editor = TextBasedEditor()
        assert editor is not None

        # Test script parser functionality
        # Test with non-existent file (should return empty list)
        result = ScriptParser.parse(Path("/nonexistent/file.txt"))
        assert isinstance(result, list)
        assert len(result) == 0


class TestPhase2WorkflowEnhancement:
    """Test Phase 2 workflow enhancement features"""

    def test_color_grading_assistant_functionality(self):
        """Test color grading module initialization"""
        from src.ai.color_grading_assistant import ColorGradingAssistant

        # Test class can be instantiated
        assistant = ColorGradingAssistant(resolve=None)  # None for testing
        assert assistant is not None
        assert hasattr(assistant, "apply_grade")

    def test_shot_classifier_functionality(self):
        """Test shot classifier module initialization and shot types"""
        from src.ai.shot_classifier import ShotClassifier, ShotType

        # Test class can be instantiated
        classifier = ShotClassifier()
        assert classifier is not None

        # Test shot type enum values
        assert ShotType.WIDE.value == "wide"
        assert isinstance(ShotType.WIDE, ShotType)
        assert hasattr(ShotType, "CLOSEUP")
        assert hasattr(ShotType, "MEDIUM")

    def test_broll_enhancement_functionality(self):
        """Test enhanced B-roll module initialization"""
        from src.broll.selector import EnhancedBrollSelector

        # Test class can be instantiated
        selector = EnhancedBrollSelector()
        assert selector is not None
        assert hasattr(selector, "select_broll")

    def test_audio_ducking_enhancement_functionality(self):
        """Test enhanced audio ducking module initialization"""
        from src.audio.auto_ducking import EnhancedAutoDucking

        # Test class can be instantiated
        ducking = EnhancedAutoDucking()
        assert ducking is not None
        assert hasattr(ducking, "apply_ducking")


class TestPhase3AdvancedIntelligence:
    """Test Phase 3 advanced intelligence features"""

    def test_export_queue_manager_functionality(self):
        """Test export queue manager module initialization and status enum"""
        from src.export.export_queue_manager import ExportQueueManager, ExportStatus

        # Test class can be instantiated
        manager = ExportQueueManager()
        assert manager is not None

        # Test export status enum values
        assert ExportStatus.COMPLETED.value == "completed"
        assert isinstance(ExportStatus.COMPLETED, ExportStatus)
        assert hasattr(ExportStatus, "PENDING")
        assert hasattr(ExportStatus, "FAILED")

    def test_quality_analyzer_functionality(self):
        """Test quality analyzer module initialization and severity enum"""
        from src.core.quality_analyzer import QualityAnalyzer, Severity

        # Test class can be instantiated
        analyzer = QualityAnalyzer()
        assert analyzer is not None

        # Test severity enum values
        assert Severity.CRITICAL.value == "critical"
        assert isinstance(Severity.CRITICAL, Severity)
        assert hasattr(Severity, "HIGH")
        assert hasattr(Severity, "MEDIUM")
        assert hasattr(Severity, "LOW")

    def test_project_manager_functionality(self):
        """Test project manager module initialization"""
        from src.project.project_manager import ProjectManager

        # Test class can be instantiated
        manager = ProjectManager()
        assert manager is not None
        assert hasattr(manager, "create_project")

    def test_multicam_smartswitch_functionality(self):
        """Test multicam smartswitch module initialization"""
        from src.director.multicam_smartswitch import MulticamSmartSwitch

        # Test class can be instantiated
        smartswitch = MulticamSmartSwitch()
        assert smartswitch is not None
        assert hasattr(smartswitch, "switch_cameras")

    def test_magic_mask_automation_functionality(self):
        """Test magic mask automation module initialization"""
        from src.ai.magic_mask_automation import MagicMaskAutomation

        # Test class can be instantiated
        automation = MagicMaskAutomation(resolve=None)  # None for testing
        assert automation is not None
        assert hasattr(automation, "create_magic_mask")

    def test_voice_processor_functionality(self):
        """Test voice processor module initialization"""
        from src.ai.voice_processor import VoiceProcessor

        # Test class can be instantiated
        processor = VoiceProcessor()
        assert processor is not None
        assert hasattr(processor, "process_voice")


class TestPhase4Integration:
    """Test Phase 4 integration features"""

    def test_one_click_orchestrator_functionality(self):
        """Test one-click orchestrator module initialization and config"""
        from src.core.one_click_video import OneClickConfig, OneClickVideo

        # Test classes can be instantiated
        orchestrator = OneClickVideo()
        assert orchestrator is not None

        # Test config dataclass
        config = OneClickConfig()
        assert config is not None
        assert hasattr(config, "min_quality_score")
        assert isinstance(config.min_quality_score, float)

    def test_all_features_integration(self):
        """Test that all 15 features can be imported and initialized together"""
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

        # Test all classes can be instantiated
        instances = [
            AutoCaptionGenerator(),
            ColorGradingAssistant(resolve=None),
            MagicMaskAutomation(resolve=None),
            ShotClassifier(),
            SmartReframe(resolve=None),
            VoiceProcessor(),
            EnhancedAutoDucking(),
            FairlightAutomation(resolve=None),
            EnhancedBrollSelector(),
            OneClickVideo(),
            QualityAnalyzer(),
            MulticamSmartSwitch(),
            TextBasedEditor(),
            ExportQueueManager(),
            ProjectManager(),
        ]

        # Verify all instances were created successfully
        assert len(instances) == 15
        assert all(inst is not None for inst in instances)


class TestConfiguration:
    """Test V5 configuration system"""

    def test_features_v5_config_functionality(self):
        """Test V5 configuration classes and function"""
        from src.config.features_v5 import (
            AutoCaptionConfig,
            FairlightConfig,
            SmartReframeConfig,
            get_v5_config,
        )

        # Test config classes exist and can be instantiated
        assert AutoCaptionConfig is not None
        assert FairlightConfig is not None
        assert SmartReframeConfig is not None

        # Test config function exists and is callable
        assert callable(get_v5_config)
        assert get_v5_config is not None

    def test_config_initialization(self):
        """Test config initialization and structure"""
        from src.config.features_v5 import get_v5_config

        config = get_v5_config()
        assert config is not None

        # Test config has expected attributes
        assert hasattr(config, "auto_caption")
        assert hasattr(config, "fairlight")
        assert config.auto_caption is not None
        assert config.fairlight is not None

        # Test config structure
        assert isinstance(config.auto_caption, AutoCaptionConfig)
        assert isinstance(config.fairlight, FairlightConfig)


class TestConvenienceFunctions:
    """Test convenience functions"""

    def test_quick_functions_exist_and_callable(self):
        """Test that quick/convenience functions exist and are callable"""
        from src.ai.color_grading_assistant import quick_cinematic_grade
        from src.ai.smart_reframe import reframe_for_platform
        from src.core.one_click_video import one_click_magic
        from src.core.quality_analyzer import quick_quality_check
        from src.export.export_queue_manager import quick_multi_platform_export
        from src.project.project_manager import quick_project_setup

        # Test all functions exist and are callable
        functions = [
            reframe_for_platform,
            quick_cinematic_grade,
            quick_multi_platform_export,
            quick_quality_check,
            quick_project_setup,
            one_click_magic,
        ]

        assert len(functions) == 6
        assert all(fn is not None for fn in functions)
        assert all(callable(fn) for fn in functions)

        # Verify function signatures exist (they should be callable)
        for fn in functions:
            assert hasattr(fn, "__call__")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
