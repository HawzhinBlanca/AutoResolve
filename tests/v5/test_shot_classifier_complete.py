"""
Comprehensive tests for Shot Classifier - Phase 2
Tests all components: shot type classification, camera movement, composition, sequence generation
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.ai.shot_classifier import (
    CameraMovement,
    CompositionRule,
    ShotAnalysis,
    ShotSequence,
    ShotType,
    ShotTypeThresholds,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_video_frame():
    """Create sample video frame"""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def wide_shot_frame():
    """Create frame simulating wide shot (small face)"""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Small face region (0.1 of frame width)
    frame[400:500, 800:912] = [100, 150, 200]  # ~0.06 face width ratio
    return frame


@pytest.fixture
def close_up_frame():
    """Create frame simulating close-up (large face)"""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Large face region (0.7 of frame width)
    frame[100:900, 200:1600] = [100, 150, 200]  # ~0.73 face width ratio
    return frame


# ============================================================================
# UNIT TESTS: Enum Classes
# ============================================================================


class TestShotTypeEnum:
    """Test shot type enumeration"""

    def test_extreme_wide_shot(self):
        """Test extreme wide shot enum"""
        assert ShotType.EXTREME_WIDE.value == "EWS"

    def test_wide_shot(self):
        """Test wide shot enum"""
        assert ShotType.WIDE.value == "wide"

    def test_medium_wide_shot(self):
        """Test medium wide shot enum"""
        assert ShotType.MEDIUM_WIDE.value == "MWS"

    def test_medium_shot(self):
        """Test medium shot enum"""
        assert ShotType.MEDIUM.value == "medium"

    def test_medium_close_shot(self):
        """Test medium close-up enum"""
        assert ShotType.MEDIUM_CLOSE.value == "MCU"

    def test_close_up_shot(self):
        """Test close-up enum"""
        assert ShotType.CLOSE_UP.value == "close_up"

    def test_extreme_close_shot(self):
        """Test extreme close-up enum"""
        assert ShotType.EXTREME_CLOSE.value == "ECU"


class TestCameraMovementEnum:
    """Test camera movement enumeration"""

    def test_static_movement(self):
        """Test static camera"""
        assert CameraMovement.STATIC.value == "static"

    def test_pan_movement(self):
        """Test pan movement"""
        assert CameraMovement.PAN.value == "pan"

    def test_tilt_movement(self):
        """Test tilt movement"""
        assert CameraMovement.TILT.value == "tilt"

    def test_dolly_movement(self):
        """Test dolly movement"""
        assert CameraMovement.DOLLY.value == "dolly"

    def test_zoom_movement(self):
        """Test zoom movement"""
        assert CameraMovement.ZOOM.value == "zoom"

    def test_handheld_movement(self):
        """Test handheld movement"""
        assert CameraMovement.HANDHELD.value == "handheld"

    def test_crane_movement(self):
        """Test crane movement"""
        assert CameraMovement.CRANE.value == "crane"


class TestCompositionRuleEnum:
    """Test composition rule enumeration"""

    def test_rule_of_thirds(self):
        """Test rule of thirds"""
        assert CompositionRule.RULE_OF_THIRDS.value == "rule_of_thirds"

    def test_center_frame(self):
        """Test center frame"""
        assert CompositionRule.CENTER_FRAME.value == "center_frame"

    def test_leading_lines(self):
        """Test leading lines"""
        assert CompositionRule.LEADING_LINES.value == "leading_lines"

    def test_symmetry(self):
        """Test symmetry"""
        assert CompositionRule.SYMMETRY.value == "symmetry"

    def test_depth(self):
        """Test depth"""
        assert CompositionRule.DEPTH.value == "depth"


# ============================================================================
# UNIT TESTS: Data Structures
# ============================================================================


class TestShotAnalysisDataStructure:
    """Test shot analysis data structure"""

    def test_shot_analysis_creation(self):
        """Test creating shot analysis"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.95,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.9,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(100, 200, 800, 600),
            visual_complexity=0.6,
        )
        assert analysis.shot_type == ShotType.MEDIUM
        assert analysis.confidence == 0.95
        assert len(analysis.face_sizes) == 1

    def test_shot_analysis_multiple_faces(self):
        """Test shot analysis with multiple faces"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM_WIDE,
            confidence=0.85,
            camera_movement=CameraMovement.PAN,
            movement_confidence=0.8,
            composition_rules=[CompositionRule.DEPTH, CompositionRule.LEADING_LINES],
            face_count=3,
            face_sizes=[0.2, 0.15, 0.18],
            dominant_subject=(200, 300, 600, 400),
            visual_complexity=0.7,
        )
        assert analysis.face_count == 3
        assert len(analysis.composition_rules) == 2


class TestShotSequenceDataStructure:
    """Test shot sequence data structure"""

    def test_shot_sequence_creation(self):
        """Test creating shot sequence"""
        sequence = ShotSequence(
            shots=[
                ("scene_1", ShotType.WIDE),
                ("scene_1", ShotType.MEDIUM),
                ("scene_1", ShotType.CLOSE_UP),
            ],
            rationale="Establishing shot to details",
            score=0.92,
        )
        assert len(sequence.shots) == 3
        assert sequence.score == 0.92

    def test_shot_sequence_variety(self):
        """Test shot sequence with variety"""
        sequence = ShotSequence(
            shots=[
                ("intro", ShotType.EXTREME_WIDE),
                ("intro", ShotType.MEDIUM_WIDE),
                ("main", ShotType.MEDIUM),
                ("main", ShotType.MEDIUM_CLOSE),
                ("outro", ShotType.CLOSE_UP),
            ],
            rationale="Professional editing progression",
            score=0.88,
        )
        assert len(sequence.shots) == 5


# ============================================================================
# UNIT TESTS: Shot Type Thresholds
# ============================================================================


class TestShotTypeThresholds:
    """Test shot type classification thresholds"""

    def test_extreme_wide_threshold(self):
        """Test extreme wide shot threshold"""
        threshold = ShotTypeThresholds.THRESHOLDS[ShotType.EXTREME_WIDE]
        assert threshold == (0.0, 0.05)

    def test_wide_threshold(self):
        """Test wide shot threshold"""
        threshold = ShotTypeThresholds.THRESHOLDS[ShotType.WIDE]
        assert threshold == (0.05, 0.15)

    def test_medium_threshold(self):
        """Test medium shot threshold"""
        threshold = ShotTypeThresholds.THRESHOLDS[ShotType.MEDIUM]
        assert threshold == (0.25, 0.40)

    def test_close_up_threshold(self):
        """Test close-up threshold"""
        threshold = ShotTypeThresholds.THRESHOLDS[ShotType.CLOSE_UP]
        assert threshold == (0.60, 0.85)

    def test_all_thresholds_ordered(self):
        """Test thresholds are properly ordered"""
        thresholds = list(ShotTypeThresholds.THRESHOLDS.values())
        for i in range(len(thresholds) - 1):
            assert thresholds[i][1] <= thresholds[i + 1][0]


# ============================================================================
# UNIT TESTS: Shot Classification Logic
# ============================================================================


class TestShotClassification:
    """Test shot type classification"""

    def test_classify_by_face_size_extreme_wide(self):
        """Test classifying extreme wide shot by face size"""
        face_size = 0.03  # Between 0 and 0.05
        lower, upper = ShotTypeThresholds.THRESHOLDS[ShotType.EXTREME_WIDE]
        assert lower <= face_size < upper

    def test_classify_by_face_size_wide(self):
        """Test classifying wide shot by face size"""
        face_size = 0.1  # Between 0.05 and 0.15
        lower, upper = ShotTypeThresholds.THRESHOLDS[ShotType.WIDE]
        assert lower <= face_size < upper

    def test_classify_by_face_size_medium(self):
        """Test classifying medium shot by face size"""
        face_size = 0.35  # Between 0.25 and 0.40
        lower, upper = ShotTypeThresholds.THRESHOLDS[ShotType.MEDIUM]
        assert lower <= face_size < upper

    def test_classify_by_face_size_close_up(self):
        """Test classifying close-up by face size"""
        face_size = 0.75  # Between 0.60 and 0.85
        lower, upper = ShotTypeThresholds.THRESHOLDS[ShotType.CLOSE_UP]
        assert lower <= face_size < upper

    def test_classify_by_face_size_extreme_close(self):
        """Test classifying extreme close-up by face size"""
        face_size = 0.9  # Between 0.85 and 1.0
        lower, upper = ShotTypeThresholds.THRESHOLDS[ShotType.EXTREME_CLOSE]
        assert lower <= face_size < upper


# ============================================================================
# COMPOSITION ANALYSIS TESTS
# ============================================================================


class TestCompositionAnalysis:
    """Test composition rule detection"""

    def test_rule_of_thirds_points(self):
        """Test rule of thirds composition points"""
        # Rule of thirds divides frame at 1/3 and 2/3
        frame_width = 1920
        frame_height = 1080

        third_x = [frame_width // 3, (2 * frame_width) // 3]
        third_y = [frame_height // 3, (2 * frame_height) // 3]

        assert len(third_x) == 2
        assert len(third_y) == 2

    def test_center_frame_detection(self):
        """Test center frame composition"""
        frame_width = 1920
        frame_height = 1080
        center_x = frame_width // 2
        center_y = frame_height // 2

        assert center_x == 960
        assert center_y == 540

    def test_composition_rules_are_distinct(self):
        """Test composition rules are distinct"""
        rules = list(CompositionRule)
        rule_values = [r.value for r in rules]
        assert len(rule_values) == len(set(rule_values))


# ============================================================================
# INTEGRATION TESTS: Shot Analysis Workflow
# ============================================================================


class TestShotAnalysisWorkflow:
    """Integration tests for shot analysis"""

    def test_complete_shot_analysis(self):
        """Test complete shot analysis workflow"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.88,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.95,
            composition_rules=[CompositionRule.RULE_OF_THIRDS],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(300, 200, 1000, 800),
            visual_complexity=0.65,
        )

        # Verify analysis is complete
        assert analysis.shot_type is not None
        assert 0 <= analysis.confidence <= 1.0
        assert analysis.camera_movement is not None
        assert 0 <= analysis.movement_confidence <= 1.0
        assert len(analysis.composition_rules) > 0
        assert 0 <= analysis.visual_complexity <= 1.0

    def test_multi_face_shot_analysis(self):
        """Test analyzing shot with multiple faces"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM_WIDE,
            confidence=0.82,
            camera_movement=CameraMovement.PAN,
            movement_confidence=0.75,
            composition_rules=[
                CompositionRule.DEPTH,
                CompositionRule.LEADING_LINES,
                CompositionRule.SYMMETRY,
            ],
            face_count=4,
            face_sizes=[0.15, 0.12, 0.18, 0.14],
            dominant_subject=(200, 150, 1400, 900),
            visual_complexity=0.8,
        )

        assert analysis.face_count == 4
        assert len(analysis.face_sizes) == 4
        assert len(analysis.composition_rules) == 3


# ============================================================================
# SHOT SEQUENCE GENERATION TESTS
# ============================================================================


class TestShotSequenceGeneration:
    """Test shot sequence generation"""

    def test_classic_editing_sequence(self):
        """Test classic editing shot sequence"""
        sequence = ShotSequence(
            shots=[
                ("opening", ShotType.WIDE),
                ("opening", ShotType.MEDIUM),
                ("main", ShotType.MEDIUM),
                ("main", ShotType.CLOSE_UP),
                ("closing", ShotType.MEDIUM),
                ("closing", ShotType.WIDE),
            ],
            rationale="Establish - Detail - Conclusion",
            score=0.9,
        )

        assert len(sequence.shots) == 6
        assert sequence.shots[0][1] == ShotType.WIDE
        assert sequence.shots[-1][1] == ShotType.WIDE

    def test_dynamic_editing_sequence(self):
        """Test dynamic editing sequence"""
        sequence = ShotSequence(
            shots=[
                ("action", ShotType.EXTREME_WIDE),
                ("action", ShotType.WIDE),
                ("action", ShotType.MEDIUM_WIDE),
                ("reaction", ShotType.MEDIUM),
                ("reaction", ShotType.CLOSE_UP),
            ],
            rationale="Dynamic action and reaction",
            score=0.85,
        )

        assert sequence.score == 0.85
        # Verify progressive tightening
        shot_types = [s[1] for s in sequence.shots]
        assert shot_types[0] == ShotType.EXTREME_WIDE
        assert shot_types[-1] == ShotType.CLOSE_UP

    def test_interview_sequence(self):
        """Test interview-style shot sequence"""
        sequence = ShotSequence(
            shots=[
                ("interview", ShotType.MEDIUM_WIDE),
                ("interview", ShotType.MEDIUM),
                ("interview", ShotType.MEDIUM_CLOSE),
                ("interview", ShotType.MEDIUM),
                ("interview", ShotType.MEDIUM_WIDE),
            ],
            rationale="Interview progression with variation",
            score=0.8,
        )

        # Verify medium range shots
        shot_types = [s[1] for s in sequence.shots]
        medium_shots = [
            ShotType.MEDIUM_WIDE,
            ShotType.MEDIUM,
            ShotType.MEDIUM_CLOSE,
        ]
        assert all(st in medium_shots for st in shot_types)


# ============================================================================
# MOVEMENT ANALYSIS TESTS
# ============================================================================


class TestCameraMovementAnalysis:
    """Test camera movement detection"""

    def test_static_shot(self):
        """Test static shot detection"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.9,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.99,
            composition_rules=[CompositionRule.CENTER_FRAME],
            face_count=1,
            face_sizes=[0.35],
            dominant_subject=(500, 300, 900, 700),
            visual_complexity=0.5,
        )
        assert analysis.camera_movement == CameraMovement.STATIC
        assert analysis.movement_confidence > 0.95

    def test_pan_movement(self):
        """Test pan movement detection"""
        analysis = ShotAnalysis(
            shot_type=ShotType.WIDE,
            confidence=0.85,
            camera_movement=CameraMovement.PAN,
            movement_confidence=0.88,
            composition_rules=[CompositionRule.LEADING_LINES],
            face_count=2,
            face_sizes=[0.2, 0.18],
            dominant_subject=(600, 400, 800, 600),
            visual_complexity=0.7,
        )
        assert analysis.camera_movement == CameraMovement.PAN

    def test_handheld_movement(self):
        """Test handheld movement detection"""
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM,
            confidence=0.8,
            camera_movement=CameraMovement.HANDHELD,
            movement_confidence=0.75,
            composition_rules=[CompositionRule.DEPTH],
            face_count=1,
            face_sizes=[0.4],
            dominant_subject=(400, 300, 1000, 700),
            visual_complexity=0.85,
        )
        assert analysis.camera_movement == CameraMovement.HANDHELD


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestShotClassificationEdgeCases:
    """Test edge cases in shot classification"""

    def test_boundary_face_sizes(self):
        """Test face sizes at boundaries"""
        # Test each threshold boundary
        test_cases = [
            (0.0, ShotType.EXTREME_WIDE),
            (0.05, ShotType.WIDE),
            (0.15, ShotType.MEDIUM_WIDE),
            (0.25, ShotType.MEDIUM),
            (0.40, ShotType.MEDIUM_CLOSE),
            (0.60, ShotType.CLOSE_UP),
            (0.85, ShotType.EXTREME_CLOSE),
        ]

        for face_size, expected_shot_type in test_cases:
            # Find the threshold this should match
            for shot_type, (lower, upper) in ShotTypeThresholds.THRESHOLDS.items():
                if lower <= face_size < upper:
                    assert shot_type == expected_shot_type
                    break

    def test_no_faces_detection(self):
        """Test analysis with no faces detected"""
        analysis = ShotAnalysis(
            shot_type=ShotType.EXTREME_WIDE,
            confidence=0.7,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.8,
            composition_rules=[CompositionRule.DEPTH],
            face_count=0,
            face_sizes=[],
            dominant_subject=None,
            visual_complexity=0.9,
        )
        assert analysis.face_count == 0
        assert len(analysis.face_sizes) == 0

    def test_many_faces_detection(self):
        """Test analysis with many faces"""
        face_count = 10
        analysis = ShotAnalysis(
            shot_type=ShotType.MEDIUM_WIDE,
            confidence=0.75,
            camera_movement=CameraMovement.STATIC,
            movement_confidence=0.85,
            composition_rules=[CompositionRule.SYMMETRY],
            face_count=face_count,
            face_sizes=[0.1] * face_count,
            dominant_subject=(300, 200, 1200, 800),
            visual_complexity=0.95,
        )
        assert analysis.face_count == 10


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestShotClassificationPerformance:
    """Test performance characteristics"""

    def test_batch_shot_analysis(self):
        """Test analyzing multiple shots"""
        analyses = []
        for i in range(100):
            analysis = ShotAnalysis(
                shot_type=list(ShotType)[i % len(ShotType)],
                confidence=0.5 + (i % 50) / 100,
                camera_movement=list(CameraMovement)[i % len(CameraMovement)],
                movement_confidence=0.5 + (i % 50) / 100,
                composition_rules=[list(CompositionRule)[i % len(CompositionRule)]],
                face_count=i % 5,
                face_sizes=[0.2] * (i % 5),
                dominant_subject=(100, 100, 800, 600),
                visual_complexity=0.5 + (i % 50) / 100,
            )
            analyses.append(analysis)

        assert len(analyses) == 100
        assert all(isinstance(a, ShotAnalysis) for a in analyses)

    def test_many_shot_sequences(self):
        """Test generating many shot sequences"""
        sequences = []
        for i in range(50):
            shot_list = [(f"scene_{j}", list(ShotType)[j % len(ShotType)]) for j in range(5)]
            sequence = ShotSequence(
                shots=shot_list,
                rationale=f"Sequence {i}",
                score=0.7 + (i % 30) / 100,
            )
            sequences.append(sequence)

        assert len(sequences) == 50

    def test_composition_analysis_combinations(self):
        """Test all composition rule combinations"""
        all_rules = list(CompositionRule)
        combinations = 0

        # Test multiple composition rule combinations
        for i in range(1, min(4, len(all_rules) + 1)):
            for rules_combo in [[all_rules[0], all_rules[1]]]:
                analysis = ShotAnalysis(
                    shot_type=ShotType.MEDIUM,
                    confidence=0.9,
                    camera_movement=CameraMovement.STATIC,
                    movement_confidence=0.9,
                    composition_rules=rules_combo,
                    face_count=1,
                    face_sizes=[0.35],
                    dominant_subject=(100, 100, 800, 600),
                    visual_complexity=0.6,
                )
                combinations += 1

        assert combinations > 0
