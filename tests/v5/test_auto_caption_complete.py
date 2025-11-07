"""
Comprehensive tests for Auto Caption Generator - Phase 1
Tests all components: configuration, validation, generation, export, animation
"""

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ai.auto_caption import (
    AutoCaptionError,
    AutoCaptionGenerator,
    CaptionPresets,
    CaptionSettingsBuilder,
    ConfigValidator,
    LanguageRepository,
    PlatformConfigurations,
    ResolveSubtitleAPI,
    Subtitle,
    SubtitleAnimator,
    SubtitleExporter,
    SubtitleTimingOptimizer,
    SubtitleTrack,
    SubtitleValidator,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_timeline():
    """Mock DaVinci Resolve timeline"""
    timeline = MagicMock()
    timeline.GetName.return_value = "Test Timeline"
    timeline.GetItemListInTrack.return_value = []
    timeline.GetSetting.return_value = 30.0
    timeline.CreateSubtitlesFromAudio.return_value = True
    timeline.ExportSubtitles.return_value = True
    return timeline


@pytest.fixture
def caption_generator():
    """Create caption generator instance"""
    return AutoCaptionGenerator()


@pytest.fixture
def sample_subtitles():
    """Create sample subtitle list"""
    return [
        Subtitle(start_time=0.0, end_time=2.5, text="Hello world", index=1, confidence=0.95),
        Subtitle(start_time=2.5, end_time=5.0, text="This is a test", index=2, confidence=0.92),
        Subtitle(
            start_time=5.0, end_time=8.0, text="Caption generation works", index=3, confidence=0.98
        ),
    ]


# ============================================================================
# UNIT TESTS: Language Repository
# ============================================================================


class TestLanguageRepository:
    """Test language support"""

    def test_get_code_english(self):
        """Test English language code"""
        assert LanguageRepository.get_code("English") == "en"

    def test_get_code_spanish(self):
        """Test Spanish language code"""
        assert LanguageRepository.get_code("Spanish") == "es"

    def test_get_code_all_languages(self):
        """Test all supported languages have codes"""
        for lang in LanguageRepository.get_all():
            code = LanguageRepository.get_code(lang)
            assert code is not None
            assert len(code) == 2  # ISO 639-1 code

    def test_is_supported_english(self):
        """Test English is supported"""
        assert LanguageRepository.is_supported("English")

    def test_is_supported_invalid(self):
        """Test invalid language"""
        assert not LanguageRepository.is_supported("Klingon")

    def test_get_all_languages(self):
        """Test get all languages"""
        langs = LanguageRepository.get_all()
        assert len(langs) >= 12
        assert "English" in langs
        assert "Spanish" in langs


# ============================================================================
# UNIT TESTS: Caption Presets
# ============================================================================


class TestCaptionPresets:
    """Test caption preset validation"""

    def test_netflix_preset_valid(self):
        """Test Netflix preset is valid"""
        assert CaptionPresets.is_valid("Netflix")

    def test_default_preset_valid(self):
        """Test Default preset is valid"""
        assert CaptionPresets.is_valid("Default")

    def test_invalid_preset(self):
        """Test invalid preset"""
        assert not CaptionPresets.is_valid("InvalidPreset")

    def test_all_presets_defined(self):
        """Test all presets are defined"""
        assert len(CaptionPresets.ALL) == 3


# ============================================================================
# UNIT TESTS: Configuration Validation
# ============================================================================


class TestConfigValidator:
    """Test configuration validation"""

    def test_validate_language_valid(self):
        """Test validation of valid language"""
        result = ConfigValidator.validate_language("English")
        assert result == "English"

    def test_validate_language_invalid(self):
        """Test validation corrects invalid language"""
        result = ConfigValidator.validate_language("Invalid")
        assert result == "English"

    def test_validate_preset_valid(self):
        """Test validation of valid preset"""
        result = ConfigValidator.validate_preset("Netflix")
        assert result == "Netflix"

    def test_validate_preset_invalid(self):
        """Test validation corrects invalid preset"""
        result = ConfigValidator.validate_preset("Invalid")
        assert result == "Netflix"


# ============================================================================
# UNIT TESTS: Caption Settings Builder
# ============================================================================


class TestCaptionSettingsBuilder:
    """Test caption settings construction"""

    def test_build_settings(self):
        """Test building caption settings"""
        settings = CaptionSettingsBuilder.build("English", "Netflix", 32, "\n")
        assert settings["languageId"] == "en"
        assert settings["captionPreset"] == "Netflix"
        assert settings["charactersPerLine"] == 32
        assert settings["lineBreak"] == "\n"

    def test_build_settings_spanish(self):
        """Test Spanish language settings"""
        settings = CaptionSettingsBuilder.build("Spanish", "Default", 30, "\n")
        assert settings["languageId"] == "es"

    def test_build_settings_all_fields(self):
        """Test all fields are present"""
        settings = CaptionSettingsBuilder.build("French", "Teletext", 25, " ")
        required_fields = ["languageId", "captionPreset", "charactersPerLine", "lineBreak"]
        for field in required_fields:
            assert field in settings


# ============================================================================
# UNIT TESTS: Platform Configurations
# ============================================================================


class TestPlatformConfigurations:
    """Test platform-specific configurations"""

    def test_youtube_config(self):
        """Test YouTube configuration"""
        config = PlatformConfigurations.get("youtube")
        assert config["format"] == "srt"
        assert config["burn_in"] == False

    def test_instagram_config(self):
        """Test Instagram configuration"""
        config = PlatformConfigurations.get("instagram")
        assert config["max_chars_per_line"] <= 32
        assert config["burn_in"] == True

    def test_tiktok_config(self):
        """Test TikTok configuration"""
        config = PlatformConfigurations.get("tiktok")
        assert config["max_lines"] == 1  # Single line for TikTok

    def test_unknown_platform_default(self):
        """Test unknown platform defaults to YouTube"""
        config = PlatformConfigurations.get("unknown")
        assert config == PlatformConfigurations.get("youtube")


# ============================================================================
# UNIT TESTS: Subtitle Timing Optimization
# ============================================================================


class TestSubtitleTimingOptimizer:
    """Test subtitle timing optimization"""

    def test_optimize_normal_timing(self):
        """Test optimization of properly timed subtitles"""
        subtitles = [
            Subtitle(0.0, 2.0, "Hello", 1),
            Subtitle(2.0, 4.0, "World", 2),
        ]
        result = SubtitleTimingOptimizer.optimize(subtitles, 0.5, 7.0)
        assert len(result) > 0
        assert all(isinstance(s, Subtitle) for s in result)

    def test_optimize_too_short(self):
        """Test extending subtitles that are too short"""
        short_sub = Subtitle(0.0, 0.1, "Quick", 1)
        result = SubtitleTimingOptimizer.optimize([short_sub], 1.0, 7.0)
        assert len(result) > 0
        assert result[0].end_time - result[0].start_time >= 1.0

    def test_optimize_too_long(self):
        """Test splitting subtitles that are too long"""
        long_sub = Subtitle(0.0, 10.0, "Hello. World. Test.", 1)
        result = SubtitleTimingOptimizer.optimize([long_sub], 0.5, 3.0)
        assert len(result) > 1  # Should be split

    def test_split_subtitle_preserves_timing(self):
        """Test split subtitles preserve total time"""
        sub = Subtitle(0.0, 10.0, "First. Second. Third.", 1)
        result = SubtitleTimingOptimizer.optimize([sub], 0.5, 3.0)
        if len(result) > 1:
            assert result[-1].end_time == 10.0


# ============================================================================
# UNIT TESTS: Subtitle Data Classes
# ============================================================================


class TestSubtitleDataClasses:
    """Test subtitle data structures"""

    def test_subtitle_creation(self):
        """Test creating subtitle"""
        sub = Subtitle(0.0, 2.5, "Hello", 1, 0.95)
        assert sub.start_time == 0.0
        assert sub.end_time == 2.5
        assert sub.text == "Hello"
        assert sub.confidence == 0.95

    def test_subtitle_track_creation(self):
        """Test creating subtitle track"""
        subs = [Subtitle(0.0, 2.0, "Test", 1)]
        track = SubtitleTrack(subs, "English", 10.0, "srt")
        assert track.language == "English"
        assert track.format == "srt"
        assert len(track.subtitles) == 1


# ============================================================================
# UNIT TESTS: Auto Caption Generator
# ============================================================================


class TestAutoCaptionGenerator:
    """Test main caption generator"""

    def test_generator_initialization(self):
        """Test generator initialization"""
        gen = AutoCaptionGenerator()
        assert gen.config is not None

    def test_get_supported_languages(self):
        """Test getting supported languages"""
        gen = AutoCaptionGenerator()
        langs = gen.get_supported_languages()
        assert len(langs) >= 12
        assert "English" in langs

    def test_repr(self):
        """Test string representation"""
        gen = AutoCaptionGenerator()
        repr_str = repr(gen)
        assert "AutoCaptionGenerator" in repr_str
        assert "English" in repr_str


# ============================================================================
# INTEGRATION TESTS: With Mocked Timeline
# ============================================================================


class TestAutoCaptionIntegration:
    """Integration tests with mocked Resolve API"""

    def test_generate_captions_success(self, caption_generator, mock_timeline):
        """Test successful caption generation"""
        result = caption_generator.generate_captions(mock_timeline, "English", "Netflix")
        assert result == True
        mock_timeline.CreateSubtitlesFromAudio.assert_called_once()

    def test_generate_captions_no_timeline(self, caption_generator):
        """Test caption generation without timeline fails"""
        with pytest.raises(AutoCaptionError):
            caption_generator.generate_captions(None, "English")

    def test_export_subtitles_call(self, caption_generator, mock_timeline):
        """Test subtitle export is called"""
        # Mock the config to have export_formats
        caption_generator.config.export_formats = ["srt", "vtt"]
        result = caption_generator.export_subtitles(mock_timeline, "/tmp/output.srt", "srt")
        assert isinstance(result, bool)

    def test_animate_subtitles_call(self, caption_generator, mock_timeline):
        """Test subtitle animation is called"""
        result = caption_generator.animate_subtitles(mock_timeline, "highlight")
        assert isinstance(result, bool)


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestAutoCaptionEdgeCases:
    """Test edge cases and error conditions"""

    def test_empty_subtitle_list(self):
        """Test handling empty subtitle list"""
        result = SubtitleTimingOptimizer.optimize([], 0.5, 7.0)
        assert result == []

    def test_single_subtitle(self):
        """Test handling single subtitle"""
        sub = Subtitle(0.0, 2.0, "Hello", 1)
        result = SubtitleTimingOptimizer.optimize([sub], 0.5, 7.0)
        assert len(result) >= 1

    def test_zero_duration_subtitle(self):
        """Test handling zero duration"""
        sub = Subtitle(1.0, 1.0, "Invalid", 1)
        result = SubtitleTimingOptimizer.optimize([sub], 0.5, 7.0)
        assert len(result) > 0

    def test_overlapping_subtitles(self):
        """Test handling overlapping subtitles"""
        subs = [
            Subtitle(0.0, 2.0, "Hello", 1),
            Subtitle(1.5, 3.0, "Overlap", 2),  # Overlaps with first
        ]
        result = SubtitleTimingOptimizer.optimize(subs, 0.5, 7.0)
        assert len(result) >= 2


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestAutoCaptionPerformance:
    """Test performance characteristics"""

    def test_large_subtitle_list(self):
        """Test handling large subtitle list"""
        subs = [Subtitle(float(i), float(i + 2), f"Caption {i}", i) for i in range(1000)]
        result = SubtitleTimingOptimizer.optimize(subs, 0.5, 7.0)
        assert len(result) == 1000

    def test_long_subtitle_text(self):
        """Test handling long subtitle text"""
        long_text = "This is a very long subtitle text. " * 10
        sub = Subtitle(0.0, 5.0, long_text, 1)
        result = SubtitleTimingOptimizer.optimize([sub], 0.5, 7.0)
        assert len(result) > 0
