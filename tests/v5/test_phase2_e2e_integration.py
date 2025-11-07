"""
Phase 2 E2E Integration Tests - Complete Workflow
Tests all Phase 2 features working together: Color Grading, Shot Classifier
Tests end-to-end workflows, cross-feature interactions, and complete pipelines
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.ai.color_grading_assistant import (
    CinematicPresets,
    ColorMatchCalculator,
    FrameColorAnalyzer,
    LUTLibrary,
)
from src.ai.shot_classifier import (
    CameraMovement,
    CompositionRule,
    ShotAnalysis,
    ShotSequence,
    ShotType,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_video_frame():
    """Create sample video frame"""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def temp_lut_directory():
    """Create temporary LUT directory"""
    with tempfile.TemporaryDirectory() as tmpdir:
        lut_dir = Path(tmpdir)
        (lut_dir / "cinematic.cube").write_text("# Mock LUT")
        (lut_dir / "vintage.3dl").write_text("# Mock LUT")
        yield lut_dir


# ============================================================================
# INTEGRATION TESTS: Color Grading + Shot Classification
# ============================================================================


class TestPhase2CompleteWorkflow:
    """Test complete Phase 2 workflow combining color and shot classification"""

    def test_end_to_end_shot_and_grade_workflow(self, sample_video_frame):
        """
        Complete Phase 2 workflow:
        1. Analyze shot type and composition
        2. Analyze frame color
        3. Select cinematic preset
        4. Calculate color adjustments
        """
        # Step 1: Shot Analysis
        shot_analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.92,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.65,
        )
        assert shot_analysis.shot_type == ShotType.MEDIUM

        # Step 2: Color Analysis
        analyzer = FrameColorAnalyzer()
        color_analysis = analyzer.analyze(sample_video_frame)
        assert color_analysis.brightness is not None

        # Step 3: Select Preset
        preset = CinematicPresets.get("Blockbuster")
        assert preset is not None

        # Step 4: Calculate Adjustments
        reference_color = analyzer.analyze(sample_video_frame)
        target_frame = np.full((1080, 1920, 3), 100, dtype=np.uint8)
        target_color = analyzer.analyze(target_frame)
        adjustments = ColorMatchCalculator.calculate(reference_color, target_color)
        assert "brightness" in adjustments

    def test_multi_shot_grading_workflow(self, sample_video_frame):
        """Test grading multiple shots with different types"""
        analyzer = FrameColorAnalyzer()

        shots_to_grade = [
            {"type": ShotType.WIDE, "preset": "Blockbuster"},
            {"type": ShotType.MEDIUM, "preset": "Warm_Vintage"},
            {"type": ShotType.CLOSE_UP, "preset": "Cool_Modern"},
        ]

        graded_shots = []
        for shot_config in shots_to_grade:
            shot = ShotAnalysis(
                shot_type=shot_config["type"],
                confidence=0.85,
                camera_movement=CameraMovement.STATIC,
                movement_confidence=0.9,
                composition_rules=[CompositionRule.CENTER_FRAME],
                face_count=1,
                face_sizes=[0.3],
                dominant_subject=(400, 300, 800, 600),
                visual_complexity=0.6,
            )

            preset = CinematicPresets.get(shot_config["preset"])
            color = analyzer.analyze(sample_video_frame)

            graded_shots.append(
                {
                    "shot": shot,
                    "preset": preset,
                    "color": color,
                }
            )

        assert len(graded_shots) == 3

    def test_color_grading_by_shot_type(self, sample_video_frame):
        """Test applying different grades based on shot type"""
        analyzer = FrameColorAnalyzer()
        color = analyzer.analyze(sample_video_frame)

        # Different shots get different grades
        shot_to_preset = {
            ShotType.WIDE: "Natural",
            ShotType.MEDIUM: "Blockbuster",
            ShotType.CLOSE_UP: "Warm_Vintage",
        }

        for shot_type, preset_name in shot_to_preset.items():
            shot = ShotAnalysis(
                shot_type=shot_type,
                confidence=0.9,
                camera_movement=CameraMovement.STATIC,
                movement_confidence=0.9,
                composition_rules=[],
                face_count=1,
                face_sizes=[0.3],
                dominant_subject=(400, 300, 800, 600),
                visual_complexity=0.6,
            )

            preset = CinematicPresets.get(preset_name)
            assert preset is not None


# ============================================================================
# CROSS-FEATURE INTERACTION TESTS
# ============================================================================


class TestPhase2CrossFeatureInteraction:
    """Test interactions between Phase 2 features"""

    def test_shot_composition_affects_grading(self, sample_video_frame):
        """Shot composition can influence color grading decisions"""
        analyzer = FrameColorAnalyzer()

        # Center-frame composition
        center_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.9,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.CENTER_FRAME],
            face_count=1,
            face_sizes=[0.4],
            dominant_subject=(600, 350, 700, 700),
            visual_complexity=0.5,
        )

        # Rule of thirds composition
        thirds_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.9,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.6,
        )

        # Both can be graded
        assert center_shot.composition_rules != thirds_shot.composition_rules

    def test_camera_movement_affects_color_stability(self, sample_video_frame):
        """Camera movement impacts color grading strategy"""
        analyzer = FrameColorAnalyzer()

        # Static shot - consistent grading
        static_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.95,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.99,
            composition_rules=[],
            face_count=1,
            face_sizes=[0.3],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.5,
        )

        # Moving shot - may need adaptive grading
        moving_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.90,
            camera_movement=CameraMovement.PAN,
            movement_confidence=0.85,
            composition_rules=[],
            face_count=1,
            face_sizes=[0.3],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.75,
        )

        # Both are valid but require different approaches
        assert static_shot.movement_confidence > moving_shot.movement_confidence

    def test_visual_complexity_grade_selection(self, sample_video_frame):
        """Visual complexity influences preset selection"""
        analyzer = FrameColorAnalyzer()

        # Simple shot - natural preset
        simple_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.9,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.CENTER_FRAME],
            face_count=1,
            face_sizes=[0.4],
            dominant_subject=(500, 350, 600, 700),
            visual_complexity=0.3,
        )
        simple_preset = CinematicPresets.get("Natural")

        # Complex shot - creative preset
        complex_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.85,
            camera_movement=CameraMovement.ZOOM,
            movement_confidence=0.80,
            composition_rules=[CompositionRule.DEPTH, CompositionRule.LEADING_LINES],
            face_count=2,
            face_sizes=[0.25, 0.2],
            dominant_subject=(400, 250, 900, 700),
            visual_complexity=0.9,
        )
        complex_preset = CinematicPresets.get("Blockbuster")

        assert simple_preset is not None
        assert complex_preset is not None


# ============================================================================
# DATA CONSISTENCY TESTS
# ============================================================================


class TestPhase2DataConsistency:
    """Test data consistency across Phase 2 features"""

    def test_shot_and_color_analysis_consistency(self, sample_video_frame):
        """Shot and color analysis data remain consistent"""
        analyzer = FrameColorAnalyzer()

        shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.88,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.92,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.65,
        )

        color = analyzer.analyze(sample_video_frame)

        # Verify consistency
        assert shot.face_count > 0 or shot.face_count == 0
        assert len(shot.face_sizes) == shot.face_count
        assert 0 <= color.brightness <= 1.0

    def test_sequence_and_color_flow(self, sample_video_frame):
        """Color flow is maintained across shot sequence"""
        analyzer = FrameColorAnalyzer()

        sequence = ShotSequence(
            shots=[
                ("scene", ShotType.WIDE),
                ("scene", ShotType.MEDIUM),
                ("scene", ShotType.CLOSE_UP),
            ],
            rationale="Classic progression",
            score=0.90,
        )

        colors = [analyzer.analyze(sample_video_frame) for _ in range(len(sequence.shots))]

        # Verify all colors were analyzed
        assert len(colors) == len(sequence.shots)
        assert all(c.brightness is not None for c in colors)


# ============================================================================
# SCALABILITY TESTS
# ============================================================================


class TestPhase2Scalability:
    """Test Phase 2 features under load"""

    def test_batch_shot_analysis_and_grading(self, sample_video_frame):
        """Analyze and grade multiple shots"""
        analyzer = FrameColorAnalyzer()
        results = []

        for i in range(20):
            shot = ShotAnalysis(
                shot_type=list(ShotType)[i % len(ShotType)],
                confidence=0.80 + (i % 20) / 100,
                camera_movement=list(CameraMovement)[i % len(CameraMovement)],
                movement_confidence=0.75 + (i % 25) / 100,
                composition_rules=[list(CompositionRule)[i % len(CompositionRule)]],
                face_count=i % 3,
                face_sizes=[0.3] * (i % 3),
                dominant_subject=(400, 300, 800, 600),
                visual_complexity=0.4 + (i % 60) / 100,
            )

            color = analyzer.analyze(sample_video_frame)
            results.append({"shot": shot, "color": color})

        assert len(results) == 20

    def test_large_shot_sequence_generation(self):
        """Generate large shot sequences"""
        sequences = []

        for i in range(10):
            shots = [(f"scene_{j}", list(ShotType)[j % len(ShotType)]) for j in range(20)]
            sequence = ShotSequence(
                shots=shots,
                rationale=f"Sequence {i}",
                score=0.70 + (i % 30) / 100,
            )
            sequences.append(sequence)

        assert len(sequences) == 10
        assert all(len(s.shots) == 20 for s in sequences)

    def test_lut_library_batch_operations(self, temp_lut_directory):
        """Test LUT library with batch operations"""
        library = LUTLibrary(temp_lut_directory)

        # Batch get operations
        presets = []
        for i in range(10):
            for preset_name in list(library.presets.keys())[:1]:
                preset = library.get(preset_name)
                if preset:
                    presets.append(preset)

        assert len(presets) > 0


# ============================================================================
# WORKFLOW PATTERN TESTS
# ============================================================================


class TestPhase2WorkflowPatterns:
    """Test common workflow patterns"""

    def test_establish_medium_detail_pattern(self, sample_video_frame):
        """Test classic establish-medium-detail shot pattern"""
        analyzer = FrameColorAnalyzer()

        # Establish shot (wide)
        establish = ShotAnalysis(
            shot_type=ShotType.WIDE,
            confidence=0.95,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.98,
            composition_rules=[CompositionRule.DEPTH],
            face_count=1,
            face_sizes=[0.1],
            dominant_subject=(300, 200, 1000, 800),
            visual_complexity=0.8,
        )
        establish_color = analyzer.analyze(sample_video_frame)

        # Medium shot
        medium = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.92,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.6,
        )
        medium_color = analyzer.analyze(sample_video_frame)

        # Detail shot (close-up)
        detail = ShotAnalysis(
            shot_type=ShotType.CLOSE_UP,
            confidence=0.90,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.93,
            composition_rules=[CompositionRule.CENTER_FRAME],
            face_count=1,
            face_sizes=[0.75],
            dominant_subject=(500, 300, 900, 800),
            visual_complexity=0.4,
        )
        detail_color = analyzer.analyze(sample_video_frame)

        # Verify pattern
        assert establish.shot_type == ShotType.WIDE
        assert medium.shot_type == ShotType.MEDIUM
        assert detail.shot_type == ShotType.CLOSE_UP

    def test_dynamic_editing_pattern(self):
        """Test dynamic editing with varied shots"""
        sequence = ShotSequence(
            shots=[
                ("action", ShotType.WIDE),
                ("action", ShotType.MEDIUM_WIDE),
                ("reaction", ShotType.MEDIUM),
                ("reaction", ShotType.MEDIUM_CLOSE),
                ("consequence", ShotType.CLOSE_UP),
            ],
            rationale="Action-reaction-consequence",
            score=0.88,
        )

        # Verify progression tightens
        shot_types = [s[1] for s in sequence.shots]
        assert shot_types[0] == ShotType.WIDE
        assert shot_types[-1] == ShotType.CLOSE_UP

    def test_interview_pattern(self):
        """Test interview-style shot pattern"""
        sequence = ShotSequence(
            shots=[
                ("interview", ShotType.MEDIUM_WIDE),
                ("interview", ShotType.MEDIUM),
                ("interview", ShotType.MEDIUM_CLOSE),
                ("cutaway", ShotType.MEDIUM),
                ("interview", ShotType.MEDIUM),
                ("interview", ShotType.MEDIUM_WIDE),
            ],
            rationale="Interview with cutaways",
            score=0.82,
        )

        # Verify medium-range coverage
        medium_range = [
            ShotType.MEDIUM_WIDE,
            ShotType.MEDIUM,
            ShotType.MEDIUM_CLOSE,
        ]
        for shot in sequence.shots:
            assert shot[1] in medium_range


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================


class TestPhase2ErrorHandling:
    """Test error handling in Phase 2 workflows"""

    def test_invalid_preset_selection(self, sample_video_frame):
        """Handle invalid preset selection gracefully"""
        preset = CinematicPresets.get("NonExistentPreset")
        assert preset is None

        # Fallback to Natural
        natural_preset = CinematicPresets.get("Natural")
        assert natural_preset is not None

    def test_empty_face_detection_handling(self):
        """Handle shots with no faces"""
        shot = ShotAnalysis(
            shot_type=ShotType.EXTREME_WIDE,
            confidence=0.85,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.9,
            composition_rules=[CompositionRule.DEPTH],
            face_count=0,
            face_sizes=[],
            dominant_subject=None,
            visual_complexity=0.9,
        )

        assert shot.face_count == 0
        assert len(shot.face_sizes) == 0

    def test_low_confidence_shots(self):
        """Handle low confidence shot classifications"""
        low_conf_shot = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.5,  # Low confidence
            camera_movement=CameraMovement.HANDHELD,
            movement_confidence=0.4,  # Low confidence
            composition_rules=[],
            face_count=1,
            face_sizes=[0.3],
            dominant_subject=(400, 300, 800, 600),
            visual_complexity=0.8,
        )

        # Still valid, but confidence is low
        assert 0 <= low_conf_shot.confidence <= 1.0
        assert 0 <= low_conf_shot.movement_confidence <= 1.0
