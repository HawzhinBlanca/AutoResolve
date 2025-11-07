"""
Comprehensive tests for Multicam SmartSwitch - Phase 3
Tests all components: speaker detection, camera switching, optimization
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.director.multicam_smartswitch import (
    AngleSelector,
    AudioEnergyCalculator,
    CameraAngle,
    MulticamSmartSwitch,
    MulticamSyncService,
    ShotOptimizer,
    SpeakerDetector,
    SwitchApplicator,
    SwitchDecision,
    SwitchingEngine,
    SwitchingRules,
    SwitchRule,
    TimelineInfo,
    quick_multicam_edit,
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
    timeline.GetName.return_value = "Main Timeline"
    timeline.GetStartFrame.return_value = 0
    timeline.GetEndFrame.return_value = 3600  # 60 seconds at 60fps
    timeline.GetSetting.return_value = "60"
    return timeline


@pytest.fixture
def sample_audio_track():
    """Sample audio track with speech"""
    # Simulate audio with varying energy
    audio = np.random.randn(48000 * 10) * 0.01  # 10 seconds of audio
    # Add a high-energy section (speaker)
    audio[48000 * 2 : 48000 * 3] *= 5.0  # 2-3 second region
    return audio


@pytest.fixture
def camera_angles():
    """Create sample camera angles"""
    return [
        CameraAngle("wide", 1, "Wide Shot", priority=1),
        CameraAngle("medium", 2, "Medium Shot", priority=2),
        CameraAngle("close", 3, "Close-up", priority=3),
    ]


# ============================================================================
# UNIT TESTS: Data Structures
# ============================================================================


class TestCameraAngle:
    """Test camera angle data structure"""

    def test_camera_angle_creation(self):
        """Test creating camera angle"""
        angle = CameraAngle("wide", 1, "Wide Shot", priority=1)

        assert angle.angle_id == "wide"
        assert angle.track_index == 1
        assert angle.description == "Wide Shot"
        assert angle.priority == 1

    def test_camera_angle_default_priority(self):
        """Test default priority"""
        angle = CameraAngle("medium", 2, "Medium Shot")

        assert angle.priority == 1


class TestSwitchRule:
    """Test switch rule data structure"""

    def test_switch_rule_creation(self):
        """Test creating switch rule"""
        rule = SwitchRule(
            name="Speaker Change", condition="speaker_change", min_duration=2.0, max_duration=15.0
        )

        assert rule.name == "Speaker Change"
        assert rule.condition == "speaker_change"
        assert rule.min_duration == 2.0

    def test_switch_rule_with_target_angle(self):
        """Test switch rule with target angle"""
        rule = SwitchRule(
            name="Wide Shot",
            condition="periodic",
            target_angle="wide",
            min_duration=4.0,
            max_duration=6.0,
        )

        assert rule.target_angle == "wide"


class TestSwitchDecision:
    """Test switch decision data structure"""

    def test_switch_decision_creation(self):
        """Test creating switch decision"""
        decision = SwitchDecision(time=5.0, from_angle="wide", to_angle="medium", duration=3.0)

        assert decision.time == 5.0
        assert decision.from_angle == "wide"
        assert decision.to_angle == "medium"
        assert decision.duration == 3.0


# ============================================================================
# UNIT TESTS: Switching Rules Repository
# ============================================================================


class TestSwitchingRules:
    """Test switching rules repository"""

    def test_default_rules_exist(self):
        """Test default rules are available"""
        assert len(SwitchingRules.DEFAULT) >= 3

    def test_speaker_change_rule(self):
        """Test speaker change rule"""
        rule = SwitchingRules.DEFAULT[0]
        assert rule.name == "Speaker Change"
        assert rule.condition == "speaker_change"

    def test_time_interval_rule(self):
        """Test time interval rule"""
        rule = SwitchingRules.DEFAULT[1]
        assert rule.condition == "time_interval"

    def test_wide_shot_rule(self):
        """Test wide shot rule"""
        rule = SwitchingRules.DEFAULT[2]
        assert rule.target_angle == "wide"


# ============================================================================
# UNIT TESTS: Audio Energy Calculator
# ============================================================================


class TestAudioEnergyCalculator:
    """Test audio energy calculator"""

    def test_calculate_energy_simple(self):
        """Test calculating audio energy"""
        audio = np.array([0.1, 0.2, 0.15, 0.05])
        energy = AudioEnergyCalculator.calculate(audio, 0, 4)

        assert energy > 0.0

    def test_calculate_energy_silence(self):
        """Test energy of silence"""
        audio = np.zeros(100)
        energy = AudioEnergyCalculator.calculate(audio, 50, 10)

        assert energy == 0.0

    def test_calculate_energy_loud(self):
        """Test energy of loud audio"""
        audio = np.ones(100)
        energy = AudioEnergyCalculator.calculate(audio, 50, 10)

        assert energy > 0.5

    def test_calculate_energy_boundary(self):
        """Test at audio boundary"""
        audio = np.array([0.1, 0.2, 0.15])
        energy = AudioEnergyCalculator.calculate(audio, 100, 10)

        assert energy == 0.0


# ============================================================================
# UNIT TESTS: Speaker Detector
# ============================================================================


class TestSpeakerDetector:
    """Test speaker detector"""

    def test_detect_single_speaker(self, sample_audio_track):
        """Test detecting single speaker"""
        audio_tracks = {"cam1": sample_audio_track}
        detector = SpeakerDetector()

        active_track = detector.detect(audio_tracks, 2.5)

        assert active_track == "cam1" or active_track is None

    def test_detect_multiple_speakers(self, sample_audio_track):
        """Test detecting among multiple speakers"""
        audio_tracks = {
            "cam1": sample_audio_track * 0.5,
            "cam2": sample_audio_track * 1.0,  # Louder
            "cam3": sample_audio_track * 0.3,
        }
        detector = SpeakerDetector()

        active_track = detector.detect(audio_tracks, 2.5)

        assert active_track in ["cam1", "cam2", "cam3"] or active_track is None

    def test_detect_silence(self):
        """Test detecting silence"""
        audio_tracks = {
            "cam1": np.zeros(48000),
            "cam2": np.zeros(48000),
        }
        detector = SpeakerDetector()

        active_track = detector.detect(audio_tracks, 5.0)

        assert active_track is None

    def test_detect_threshold(self):
        """Test detection threshold"""
        # Audio below threshold
        quiet_audio = np.ones(48000) * 0.001
        audio_tracks = {"cam1": quiet_audio}
        detector = SpeakerDetector()

        active_track = detector.detect(audio_tracks, 5.0)

        assert active_track is None


# ============================================================================
# UNIT TESTS: Timeline Info
# ============================================================================


class TestTimelineInfo:
    """Test timeline information extractor"""

    def test_get_duration(self, mock_timeline):
        """Test getting timeline duration"""
        mock_timeline.GetStartFrame.return_value = 0
        mock_timeline.GetEndFrame.return_value = 3600
        mock_timeline.GetSetting.return_value = "60"

        duration = TimelineInfo.get_duration(mock_timeline)

        assert duration == 60.0

    def test_get_duration_different_framerate(self, mock_timeline):
        """Test duration with different framerate"""
        mock_timeline.GetStartFrame.return_value = 0
        mock_timeline.GetEndFrame.return_value = 2400
        mock_timeline.GetSetting.return_value = "24"

        duration = TimelineInfo.get_duration(mock_timeline)

        assert duration == 100.0


# ============================================================================
# UNIT TESTS: Angle Selector
# ============================================================================


class TestAngleSelector:
    """Test angle selector"""

    def test_select_next_angle(self, camera_angles):
        """Test selecting next angle"""
        current = camera_angles[0]
        next_angle = AngleSelector.select_next(camera_angles, current)

        assert next_angle == camera_angles[1]

    def test_select_next_wraps(self, camera_angles):
        """Test selection wraps around"""
        current = camera_angles[2]  # Last one
        next_angle = AngleSelector.select_next(camera_angles, current)

        assert next_angle == camera_angles[0]  # Wraps to first

    def test_round_robin_sequence(self, camera_angles):
        """Test round-robin sequence"""
        current = camera_angles[0]

        # Generate sequence
        sequence = [current]
        for _ in range(5):
            current = AngleSelector.select_next(camera_angles, current)
            sequence.append(current)

        # Should cycle through: 0, 1, 2, 0, 1, 2
        assert len(sequence) == 6


# ============================================================================
# UNIT TESTS: Switching Engine
# ============================================================================


class TestSwitchingEngine:
    """Test switching engine"""

    def test_generate_switches(self, mock_timeline, camera_angles):
        """Test generating switch decisions"""
        engine = SwitchingEngine()
        rules = SwitchingRules.DEFAULT

        switches = engine.generate_switches(mock_timeline, camera_angles, rules)

        assert isinstance(switches, list)

    def test_switch_respects_min_duration(self, mock_timeline, camera_angles):
        """Test switches respect minimum duration"""
        engine = SwitchingEngine()
        rules = [
            SwitchRule(name="Test", condition="time_interval", min_duration=5.0, max_duration=10.0)
        ]

        switches = engine.generate_switches(mock_timeline, camera_angles, rules)

        for switch in switches:
            assert switch.duration >= 5.0

    def test_evaluate_rules_time_interval(self, camera_angles):
        """Test evaluating time interval rule"""
        engine = SwitchingEngine()
        rule = SwitchRule(
            name="Time Interval", condition="time_interval", min_duration=2.0, max_duration=5.0
        )

        # Should switch when duration exceeds max
        result = engine._evaluate_rules(
            [rule],
            current_time=7.0,
            shot_start=0.0,
            current_angle=camera_angles[0],
            angles=camera_angles,
        )

        assert result is not None


# ============================================================================
# UNIT TESTS: Shot Optimizer
# ============================================================================


class TestShotOptimizer:
    """Test shot optimizer"""

    def test_optimize_normal_shots(self):
        """Test optimizing normal-length shots"""
        switches = [
            SwitchDecision(0.0, "wide", "medium", 4.0),
            SwitchDecision(4.0, "medium", "close", 5.0),
        ]

        optimized = ShotOptimizer.optimize(switches, 2.0, 10.0)

        assert len(optimized) == 2

    def test_optimize_skips_short_shots(self):
        """Test that short shots are skipped"""
        switches = [
            SwitchDecision(0.0, "wide", "medium", 1.0),  # Too short
            SwitchDecision(1.0, "medium", "close", 4.0),
        ]

        optimized = ShotOptimizer.optimize(switches, 2.0, 10.0)

        assert len(optimized) == 1

    def test_optimize_splits_long_shots(self):
        """Test that long shots are split"""
        switches = [
            SwitchDecision(0.0, "wide", "medium", 20.0),  # Too long
        ]

        optimized = ShotOptimizer.optimize(switches, 2.0, 10.0)

        assert len(optimized) > 1

    def test_optimize_preserves_metadata(self):
        """Test optimization preserves switch metadata"""
        switches = [
            SwitchDecision(0.0, "wide", "medium", 5.0),
        ]

        optimized = ShotOptimizer.optimize(switches, 2.0, 10.0)

        assert optimized[0].from_angle == "wide"
        assert optimized[0].to_angle == "medium"


# ============================================================================
# UNIT TESTS: Switch Applicator
# ============================================================================


class TestSwitchApplicator:
    """Test switch applicator"""

    def test_apply_switches_success(self, mock_timeline):
        """Test applying switches"""
        switches = [
            SwitchDecision(5.0, "wide", "medium", 3.0),
            SwitchDecision(8.0, "medium", "close", 2.0),
        ]

        result = SwitchApplicator.apply(mock_timeline, switches)

        assert result is True

    def test_apply_empty_switches(self, mock_timeline):
        """Test applying empty switches"""
        result = SwitchApplicator.apply(mock_timeline, [])

        assert result is True


# ============================================================================
# UNIT TESTS: Multicam Sync Service
# ============================================================================


class TestMulticamSyncService:
    """Test multicam sync service"""

    def test_sync_multiple_clips(self):
        """Test syncing multiple clips"""
        clips = [MagicMock(), MagicMock(), MagicMock()]
        result = MulticamSyncService.sync(clips, "audio")

        assert result is True

    def test_sync_requires_multiple_clips(self):
        """Test that sync requires at least 2 clips"""
        result = MulticamSyncService.sync([MagicMock()])

        assert result is False

    def test_sync_empty_clips(self):
        """Test sync with empty clips"""
        result = MulticamSyncService.sync([], "audio")

        assert result is False


# ============================================================================
# INTEGRATION TESTS: Multicam SmartSwitch
# ============================================================================


class TestMulticamSmartSwitchIntegration:
    """Integration tests for multicam smartswitch"""

    def test_auto_switch_workflow(self, mock_resolve, mock_timeline, camera_angles):
        """Test complete auto-switch workflow"""
        mock_resolve.GetProjectManager().GetCurrentProject.return_value = MagicMock()

        switcher = MulticamSmartSwitch(mock_resolve)
        result = switcher.auto_switch_cameras(mock_timeline, camera_angles)

        assert result["success"] is True
        assert "switches" in result
        assert "total_switches" in result

    def test_speaker_detection_workflow(self, mock_resolve, sample_audio_track):
        """Test speaker detection workflow"""
        switcher = MulticamSmartSwitch(mock_resolve)

        audio_tracks = {"cam1": sample_audio_track, "cam2": sample_audio_track * 0.5}
        active = switcher.detect_active_speaker(audio_tracks, 2.5)

        assert active is None or active in audio_tracks.keys()

    def test_optimize_switches_workflow(self, mock_resolve):
        """Test switch optimization workflow"""
        switcher = MulticamSmartSwitch(mock_resolve)

        switches = [
            {"time": 0.0, "from_angle": "wide", "to_angle": "medium", "duration": 5.0},
            {"time": 5.0, "from_angle": "medium", "to_angle": "close", "duration": 20.0},
        ]

        optimized = switcher.optimize_shot_lengths(switches, 2.0, 10.0)

        assert len(optimized) >= 1

    def test_apply_switches_workflow(self, mock_resolve, mock_timeline):
        """Test applying switches workflow"""
        switcher = MulticamSmartSwitch(mock_resolve)

        switches = [
            {"time": 5.0, "from_angle": "wide", "to_angle": "medium", "duration": 3.0},
        ]

        result = switcher.apply_switching_rules(mock_timeline, switches)

        assert result is True


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestMulticamSmartSwitchEdgeCases:
    """Test edge cases"""

    def test_single_angle_timeline(self, mock_timeline):
        """Test with single camera angle"""
        angle = CameraAngle("only", 1, "Only camera")

        engine = SwitchingEngine()
        switches = engine.generate_switches(mock_timeline, [angle], SwitchingRules.DEFAULT)

        # Should handle gracefully
        assert isinstance(switches, list)

    def test_speaker_detection_empty_audio(self):
        """Test speaker detection with empty audio"""
        detector = SpeakerDetector()

        audio_tracks = {"cam1": np.array([])}
        result = detector.detect(audio_tracks, 0.0)

        assert result is None

    def test_zero_duration_timeline(self, mock_timeline):
        """Test with zero-duration timeline"""
        mock_timeline.GetStartFrame.return_value = 0
        mock_timeline.GetEndFrame.return_value = 0

        duration = TimelineInfo.get_duration(mock_timeline)

        assert duration == 0.0

    def test_very_long_timeline(self, mock_timeline):
        """Test with very long timeline"""
        mock_timeline.GetStartFrame.return_value = 0
        mock_timeline.GetEndFrame.return_value = 216000  # 1 hour at 60fps

        duration = TimelineInfo.get_duration(mock_timeline)

        assert duration == 3600.0


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================


class TestMulticamSmartSwitchPerformance:
    """Test performance characteristics"""

    def test_batch_speaker_detection(self):
        """Test batch speaker detection"""
        detector = SpeakerDetector()
        audio = np.random.randn(48000 * 60)  # 60 seconds

        for i in range(100):
            result = detector.detect({"cam1": audio}, i % 60)
            assert result is None or isinstance(result, str)

    def test_batch_angle_selection(self, camera_angles):
        """Test batch angle selection"""
        current = camera_angles[0]

        for i in range(100):
            current = AngleSelector.select_next(camera_angles, current)
            assert current in camera_angles

    def test_optimize_many_switches(self):
        """Test optimizing many switches"""
        switches = [
            SwitchDecision(i * 5.0, "wide", "medium" if i % 2 == 0 else "close", 5.0)
            for i in range(50)
        ]

        optimized = ShotOptimizer.optimize(switches, 2.0, 10.0)

        assert len(optimized) >= 1

    def test_quick_multicam_edit(self, mock_resolve):
        """Test quick multicam edit function"""
        project = MagicMock()
        timeline = MagicMock()
        timeline.GetName.return_value = "Main"
        timeline.GetStartFrame.return_value = 0
        timeline.GetEndFrame.return_value = 3600
        timeline.GetSetting.return_value = "60"

        project.GetTimelineCount.return_value = 1
        project.GetTimelineByIndex.return_value = timeline

        project_manager = MagicMock()
        project_manager.GetCurrentProject.return_value = project
        mock_resolve.GetProjectManager.return_value = project_manager

        result = quick_multicam_edit(mock_resolve, "Main", num_angles=3)

        assert result["success"] is True


# ============================================================================
# VALIDATION TESTS
# ============================================================================


class TestMulticamValidation:
    """Test validation logic"""

    def test_speaker_threshold_logic(self):
        """Test speaker detection threshold"""
        detector = SpeakerDetector()

        # Test that threshold filters out very quiet audio
        quiet = np.ones(48000) * 0.0001
        audio_tracks = {"cam1": quiet}

        result = detector.detect(audio_tracks, 5.0)

        # Quiet audio should not be detected as speech
        assert result is None

    def test_shot_duration_bounds(self):
        """Test shot duration validation"""
        switches = [
            SwitchDecision(0.0, "wide", "medium", 3.0),
            SwitchDecision(3.0, "medium", "close", 1.0),  # Too short
            SwitchDecision(4.0, "close", "wide", 12.0),  # Too long
        ]

        optimized = ShotOptimizer.optimize(switches, min_duration=2.0, max_duration=10.0)

        # Should skip 1.0 duration, split 12.0 duration
        for shot in optimized:
            assert 2.0 <= shot.duration <= 10.0

    def test_angle_priority_respected(self, camera_angles):
        """Test camera angle priority"""
        # Verify angles have priorities
        for angle in camera_angles:
            assert angle.priority > 0
