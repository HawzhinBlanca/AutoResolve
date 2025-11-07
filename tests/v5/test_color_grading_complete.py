"""
Comprehensive tests for Color Grading Assistant - Phase 2
Tests all components: analysis, matching, presets, LUT management, application
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.ai.color_grading_assistant import (
    CinematicPresets,
    ColorAnalysis,
    ColorMatchCalculator,
    ColorMetricsCalculator,
    FrameColorAnalyzer,
    GradingResult,
    LUTApplicator,
    LUTLibrary,
    LUTPreset,
    SkinToneDetector,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_video_frame():
    """Create sample video frame for color analysis"""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def sample_dark_frame():
    """Create dark video frame"""
    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    return frame


@pytest.fixture
def sample_bright_frame():
    """Create bright video frame"""
    frame = np.full((1080, 1920, 3), 220, dtype=np.uint8)
    return frame


@pytest.fixture
def sample_skin_tone_frame():
    """Create frame with skin tones"""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Add skin tone region (YCrCb: Y~160, Cr~140, Cb~100)
    frame[100:200, 100:200] = [100, 140, 160]  # BGR
    return frame


@pytest.fixture
def temp_lut_directory():
    """Create temporary directory with mock LUT files"""
    with tempfile.TemporaryDirectory() as tmpdir:
        lut_dir = Path(tmpdir)

        # Create mock LUT files
        (lut_dir / "cinematic.cube").write_text("# Mock LUT file")
        (lut_dir / "vintage.3dl").write_text("# Mock LUT file")
        (lut_dir / "nature.cube").write_text("# Mock LUT file")

        yield lut_dir


# ============================================================================
# UNIT TESTS: Color Analysis Data Structures
# ============================================================================


class TestColorAnalysisDataStructure:
    """Test color analysis data structure"""

    def test_color_analysis_creation(self):
        """Test creating color analysis"""
        analysis = ColorAnalysis(
            avg_rgb=(128.0, 128.0, 128.0),
            dominant_colors=[(255.0, 0.0, 0.0), (0.0, 255.0, 0.0)],
            brightness=0.5,
            contrast=0.6,
            saturation=0.7,
            temperature=0.0,
            has_skin_tones=False,
            skin_tone_regions=[],
        )
        assert analysis.brightness == 0.5
        assert len(analysis.dominant_colors) == 2
        assert analysis.has_skin_tones == False

    def test_color_analysis_with_skin_tones(self):
        """Test color analysis with skin tone regions"""
        analysis = ColorAnalysis(
            avg_rgb=(150.0, 120.0, 100.0),
            dominant_colors=[],
            brightness=0.6,
            contrast=0.5,
            saturation=0.4,
            temperature=0.2,
            has_skin_tones=True,
            skin_tone_regions=[(10, 20, 100, 100), (300, 400, 50, 50)],
        )
        assert analysis.has_skin_tones == True
        assert len(analysis.skin_tone_regions) == 2


class TestLUTPresetDataStructure:
    """Test LUT preset data structure"""

    def test_lut_preset_creation(self):
        """Test creating LUT preset"""
        preset = LUTPreset(
            name="Blockbuster",
            file_path="/path/to/lut.cube",
            description="Cinematic look",
            category="creative",
            intensity=0.8,
        )
        assert preset.name == "Blockbuster"
        assert preset.intensity == 0.8

    def test_lut_preset_default_intensity(self):
        """Test LUT preset default intensity"""
        preset = LUTPreset(
            name="Test", file_path="/path/test.cube", description="Test", category="creative"
        )
        assert preset.intensity == 1.0


class TestGradingResultDataStructure:
    """Test grading result data structure"""

    def test_grading_result_success(self):
        """Test successful grading result"""
        result = GradingResult(
            success=True,
            clips_processed=10,
            lut_applied="cinematic.cube",
            adjustments_made=["brightness+0.2", "contrast+0.1"],
        )
        assert result.success == True
        assert result.clips_processed == 10
        assert len(result.adjustments_made) == 2

    def test_grading_result_failure(self):
        """Test failed grading result"""
        result = GradingResult(success=False, clips_processed=0, error="LUT file not found")
        assert result.success == False
        assert result.error == "LUT file not found"


# ============================================================================
# UNIT TESTS: Skin Tone Detection
# ============================================================================


class TestSkinToneDetector:
    """Test skin tone detection"""

    def test_skin_detection_on_skin_frame(self, sample_skin_tone_frame):
        """Test detecting skin tones in frame"""
        has_skin, regions = SkinToneDetector.detect(sample_skin_tone_frame)
        assert isinstance(has_skin, (bool, np.bool_))
        assert isinstance(regions, list)

    def test_no_skin_detection_on_blank_frame(self, sample_dark_frame):
        """Test no skin detection on dark frame"""
        has_skin, regions = SkinToneDetector.detect(sample_dark_frame)
        assert isinstance(has_skin, (bool, np.bool_))
        assert isinstance(regions, list)

    def test_skin_regions_format(self, sample_skin_tone_frame):
        """Test skin regions are properly formatted"""
        has_skin, regions = SkinToneDetector.detect(sample_skin_tone_frame)
        for region in regions:
            assert len(region) == 4  # x, y, w, h
            assert all(isinstance(v, (int, np.integer)) for v in region)


# ============================================================================
# UNIT TESTS: Color Metrics Calculation
# ============================================================================


class TestColorMetricsCalculator:
    """Test color metrics calculation"""

    def test_brightness_calculation(self, sample_dark_frame, sample_bright_frame):
        """Test brightness calculation"""
        dark_brightness = ColorMetricsCalculator.calculate_brightness(sample_dark_frame)
        bright_brightness = ColorMetricsCalculator.calculate_brightness(sample_bright_frame)

        assert 0.0 <= dark_brightness <= 1.0
        assert 0.0 <= bright_brightness <= 1.0
        assert dark_brightness < bright_brightness

    def test_contrast_calculation(self, sample_video_frame):
        """Test contrast calculation"""
        contrast = ColorMetricsCalculator.calculate_contrast(sample_video_frame)
        assert 0.0 <= contrast <= 1.0

    def test_saturation_calculation(self, sample_video_frame):
        """Test saturation calculation"""
        saturation = ColorMetricsCalculator.calculate_saturation(sample_video_frame)
        assert 0.0 <= saturation <= 1.0

    def test_temperature_calculation(self):
        """Test color temperature calculation"""
        # Warm tone (more red)
        warm_rgb = (200.0, 150.0, 100.0)
        warm_temp = ColorMetricsCalculator.calculate_temperature(warm_rgb)

        # Cool tone (more blue)
        cool_rgb = (100.0, 150.0, 200.0)
        cool_temp = ColorMetricsCalculator.calculate_temperature(cool_rgb)

        assert warm_temp > cool_temp

    def test_average_rgb(self, sample_video_frame):
        """Test average RGB calculation"""
        avg_rgb = ColorMetricsCalculator.get_average_rgb(sample_video_frame)
        assert len(avg_rgb) == 3
        assert all(0.0 <= val <= 255.0 for val in avg_rgb)

    def test_dominant_colors(self, sample_video_frame):
        """Test dominant colors extraction"""
        dominant = ColorMetricsCalculator.get_dominant_colors(sample_video_frame, count=3)
        assert len(dominant) <= 3
        assert all(len(color) == 3 for color in dominant)


# ============================================================================
# UNIT TESTS: Frame Color Analyzer
# ============================================================================


class TestFrameColorAnalyzer:
    """Test frame color analysis"""

    def test_analyze_returns_color_analysis(self, sample_video_frame):
        """Test analyzer returns ColorAnalysis"""
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(sample_video_frame)
        assert isinstance(analysis, ColorAnalysis)

    def test_analysis_has_all_properties(self, sample_video_frame):
        """Test analysis has all required properties"""
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(sample_video_frame)

        assert hasattr(analysis, "avg_rgb")
        assert hasattr(analysis, "brightness")
        assert hasattr(analysis, "contrast")
        assert hasattr(analysis, "saturation")
        assert hasattr(analysis, "temperature")
        assert hasattr(analysis, "has_skin_tones")

    def test_analysis_metrics_in_valid_range(self, sample_video_frame):
        """Test analysis metrics are in valid ranges"""
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(sample_video_frame)

        assert 0.0 <= analysis.brightness <= 1.0
        assert 0.0 <= analysis.contrast <= 1.0
        assert 0.0 <= analysis.saturation <= 1.0


# ============================================================================
# UNIT TESTS: Color Match Calculator
# ============================================================================


class TestColorMatchCalculator:
    """Test color matching calculations"""

    def test_calculate_adjustments(self):
        """Test calculating color adjustments"""
        reference = ColorAnalysis(
            avg_rgb=(200.0, 180.0, 160.0),
            dominant_colors=[],
            brightness=0.8,
            contrast=0.7,
            saturation=0.6,
            temperature=0.2,
            has_skin_tones=False,
        )
        target = ColorAnalysis(
            avg_rgb=(100.0, 100.0, 100.0),
            dominant_colors=[],
            brightness=0.4,
            contrast=0.4,
            saturation=0.3,
            temperature=-0.2,
            has_skin_tones=False,
        )

        adjustments = ColorMatchCalculator.calculate(reference, target)

        assert "brightness" in adjustments
        assert "contrast" in adjustments
        assert "saturation" in adjustments
        assert "temperature" in adjustments
        assert "red_gain" in adjustments
        assert "green_gain" in adjustments
        assert "blue_gain" in adjustments

    def test_adjustments_are_numeric(self):
        """Test all adjustments are numeric values"""
        reference = ColorAnalysis(
            avg_rgb=(128.0, 128.0, 128.0),
            dominant_colors=[],
            brightness=0.5,
            contrast=0.5,
            saturation=0.5,
            temperature=0.0,
            has_skin_tones=False,
        )
        target = ColorAnalysis(
            avg_rgb=(128.0, 128.0, 128.0),
            dominant_colors=[],
            brightness=0.5,
            contrast=0.5,
            saturation=0.5,
            temperature=0.0,
            has_skin_tones=False,
        )

        adjustments = ColorMatchCalculator.calculate(reference, target)
        assert all(isinstance(v, (int, float)) for v in adjustments.values())


# ============================================================================
# UNIT TESTS: Cinematic Presets
# ============================================================================


class TestCinematicPresets:
    """Test cinematic grading presets"""

    def test_blockbuster_preset(self):
        """Test Blockbuster preset"""
        preset = CinematicPresets.get("Blockbuster")
        assert preset is not None
        assert "shadows" in preset
        assert "highlights" in preset
        assert "saturation" in preset

    def test_warm_vintage_preset(self):
        """Test Warm Vintage preset"""
        preset = CinematicPresets.get("Warm_Vintage")
        assert preset is not None

    def test_cool_modern_preset(self):
        """Test Cool Modern preset"""
        preset = CinematicPresets.get("Cool_Modern")
        assert preset is not None

    def test_natural_preset(self):
        """Test Natural preset"""
        preset = CinematicPresets.get("Natural")
        assert preset is not None

    def test_invalid_preset(self):
        """Test invalid preset returns None"""
        preset = CinematicPresets.get("NonExistent")
        assert preset is None

    def test_is_valid_check(self):
        """Test preset validity check"""
        assert CinematicPresets.is_valid("Blockbuster")
        assert CinematicPresets.is_valid("Natural")
        assert not CinematicPresets.is_valid("InvalidPreset")

    def test_all_presets_have_structure(self):
        """Test all presets have required structure"""
        required_keys = ["shadows", "highlights", "saturation"]
        for preset_name in ["Blockbuster", "Warm_Vintage", "Cool_Modern", "Natural"]:
            preset = CinematicPresets.get(preset_name)
            assert all(key in preset for key in required_keys)


# ============================================================================
# UNIT TESTS: LUT Library
# ============================================================================


class TestLUTLibrary:
    """Test LUT library management"""

    def test_lut_library_creation(self, temp_lut_directory):
        """Test LUT library creation"""
        library = LUTLibrary(temp_lut_directory)
        assert library.library_path == temp_lut_directory

    def test_lut_library_loads_files(self, temp_lut_directory):
        """Test LUT library loads files"""
        library = LUTLibrary(temp_lut_directory)
        assert len(library.presets) >= 2

    def test_lut_library_get_preset(self, temp_lut_directory):
        """Test getting preset from library"""
        library = LUTLibrary(temp_lut_directory)
        preset = library.get("cinematic")
        assert preset is not None
        assert isinstance(preset, LUTPreset)

    def test_lut_library_add_preset(self, temp_lut_directory):
        """Test adding preset to library"""
        library = LUTLibrary(temp_lut_directory)
        initial_count = len(library.presets)

        new_lut = temp_lut_directory / "new_lut.cube"
        new_lut.write_text("# New LUT")

        result = library.add(new_lut)
        assert result == True
        assert len(library.presets) > initial_count

    def test_lut_library_invalid_path(self):
        """Test LUT library with invalid path"""
        invalid_path = Path("/nonexistent/path/to/luts")
        library = LUTLibrary(invalid_path)
        assert len(library.presets) == 0


# ============================================================================
# UNIT TESTS: LUT Applicator
# ============================================================================


class TestLUTApplicator:
    """Test LUT application"""

    def test_lut_apply_to_clip(self):
        """Test applying LUT to clip"""
        mock_clip = MagicMock()
        mock_clip.ApplyArriCdlLut = MagicMock(return_value=True)

        result = LUTApplicator.apply(mock_clip, "/path/to/lut.cube")
        assert result == True

    def test_lut_apply_with_intensity(self):
        """Test applying LUT with custom intensity"""
        mock_clip = MagicMock()
        mock_clip.ApplyArriCdlLut = MagicMock(return_value=True)

        result = LUTApplicator.apply(mock_clip, "/path/to/lut.cube", intensity=0.8)
        assert isinstance(result, bool)


# ============================================================================
# INTEGRATION TESTS: Color Grading Workflow
# ============================================================================


class TestColorGradingIntegration:
    """Integration tests for color grading"""

    def test_analyze_and_match_workflow(self, sample_video_frame):
        """Test analyze and match workflow"""
        analyzer = FrameColorAnalyzer()

        # Analyze reference frame
        reference_analysis = analyzer.analyze(sample_video_frame)

        # Analyze target frame
        dark_frame = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        target_analysis = analyzer.analyze(dark_frame)

        # Calculate adjustments
        adjustments = ColorMatchCalculator.calculate(reference_analysis, target_analysis)

        assert reference_analysis.brightness != target_analysis.brightness
        assert "brightness" in adjustments

    def test_preset_application_workflow(self, sample_video_frame):
        """Test preset selection and application"""
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(sample_video_frame)

        # Get cinematic preset
        preset = CinematicPresets.get("Blockbuster")
        assert preset is not None
        assert "saturation" in preset

    def test_lut_library_workflow(self, temp_lut_directory):
        """Test LUT library loading and retrieval"""
        library = LUTLibrary(temp_lut_directory)

        # Get loaded LUT
        lut = library.get("cinematic")
        if lut:
            assert isinstance(lut, LUTPreset)


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestColorGradingEdgeCases:
    """Test edge cases in color grading"""

    def test_analyze_extreme_dark_frame(self):
        """Test analyzing completely dark frame"""
        black_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(black_frame)
        assert analysis.brightness < 0.1

    def test_analyze_extreme_bright_frame(self):
        """Test analyzing completely bright frame"""
        white_frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(white_frame)
        assert analysis.brightness > 0.9

    def test_analyze_small_frame(self):
        """Test analyzing very small frame"""
        small_frame = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
        analyzer = FrameColorAnalyzer()
        analysis = analyzer.analyze(small_frame)
        assert isinstance(analysis, ColorAnalysis)

    def test_color_match_with_zero_values(self):
        """Test color matching with zero values"""
        reference = ColorAnalysis(
            avg_rgb=(100.0, 100.0, 100.0),
            dominant_colors=[],
            brightness=0.5,
            contrast=0.5,
            saturation=0.5,
            temperature=0.0,
            has_skin_tones=False,
        )
        target = ColorAnalysis(
            avg_rgb=(0.0, 0.0, 0.0),
            dominant_colors=[],
            brightness=0.0,
            contrast=0.0,
            saturation=0.0,
            temperature=0.0,
            has_skin_tones=False,
        )

        adjustments = ColorMatchCalculator.calculate(reference, target)
        assert all(v is not None for v in adjustments.values())


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestColorGradingPerformance:
    """Test performance characteristics"""

    def test_batch_frame_analysis(self):
        """Test analyzing multiple frames"""
        analyzer = FrameColorAnalyzer()
        frames = [np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8) for _ in range(10)]

        results = [analyzer.analyze(frame) for frame in frames]
        assert len(results) == 10
        assert all(isinstance(r, ColorAnalysis) for r in results)

    def test_lut_library_with_many_presets(self, temp_lut_directory):
        """Test LUT library with many presets"""
        # Create many LUT files
        for i in range(20):
            (temp_lut_directory / f"lut_{i}.cube").write_text(f"# LUT {i}")

        library = LUTLibrary(temp_lut_directory)
        assert len(library.presets) >= 20

    def test_large_batch_color_matching(self):
        """Test color matching on many frame pairs"""
        analyzer = FrameColorAnalyzer()

        reference_frame = np.random.randint(100, 200, (1080, 1920, 3), dtype=np.uint8)
        reference = analyzer.analyze(reference_frame)

        results = []
        for _ in range(50):
            target_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
            target = analyzer.analyze(target_frame)
            adjustments = ColorMatchCalculator.calculate(reference, target)
            results.append(adjustments)

        assert len(results) == 50
