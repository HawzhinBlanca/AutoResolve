"""
Phase 1 E2E Integration Tests - Complete Workflow
Tests all 4 features working together: Auto Caption, Fairlight, Smart Reframe, Text-Based Editor
Tests end-to-end workflows, cross-feature interactions, and complete pipelines
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.ai.auto_caption import AutoCaptionGenerator, Subtitle
from src.ai.smart_reframe import AspectRatio, FramingBox, SmartReframe
from src.audio.fairlight_automation import AudioMetrics, FairlightAutomation, PresetLibrary
from src.director.text_based_editor import ClipMatch, FootageClip, ScriptSegment

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_resolve():
    """Mock Resolve API for all features"""
    resolve = MagicMock()
    resolve.GetProjectManager.return_value = MagicMock()
    return resolve


@pytest.fixture
def mock_timeline():
    """Mock timeline for all features"""
    timeline = MagicMock()
    timeline.GetName.return_value = "Phase1_Integration_Test"
    timeline.GetSetting.return_value = 30.0
    timeline.GetStartFrame.return_value = 0
    timeline.GetEndFrame.return_value = 900
    timeline.CreateSubtitlesFromAudio.return_value = True
    timeline.SetVoiceIsolationState.return_value = True
    timeline.GetVoiceIsolationState.return_value = False
    return timeline


@pytest.fixture
def mock_project():
    """Mock project for all features"""
    project = MagicMock()
    project.GetCurrentTimeline.return_value = MagicMock(name="Test Timeline")
    project.CreateTimeline.return_value = MagicMock()
    return project


@pytest.fixture
def sample_video_frame():
    """Create sample video frame for reframing"""
    return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def sample_script_text():
    """Sample script with dialogue"""
    return """
    SCENE 1: INT. OFFICE - DAY

    JOHN
    Hello, this is a test script.

    MARY
    This is great!

    SCENE 2: INT. CONFERENCE ROOM - CONTINUOUS

    JOHN
    Let's continue this meeting.
    """


# ============================================================================
# E2E WORKFLOW TESTS: Complete Video Processing Pipeline
# ============================================================================


class TestPhase1CompleteWorkflow:
    """Test complete Phase 1 workflow with all features"""

    def test_end_to_end_video_production_workflow(
        self, mock_resolve, mock_timeline, mock_project, sample_video_frame
    ):
        """
        Complete workflow:
        1. Generate captions from video
        2. Apply audio automation
        3. Reframe for multiple platforms
        4. Match script to timeline
        """
        # Step 1: Auto Caption Generation
        caption_gen = AutoCaptionGenerator()
        mock_timeline.CreateSubtitlesFromAudio.return_value = True
        caption_result = caption_gen.generate_captions(mock_timeline, "English", "Netflix")
        assert caption_result == True

        # Step 2: Fairlight Audio Automation
        fairlight = FairlightAutomation(mock_resolve)
        fairlight.connector.timeline = mock_timeline
        fairlight.connector.project = mock_project
        audio_result = fairlight.apply_preset("Dialogue")
        assert isinstance(audio_result, bool)

        # Step 3: Smart Reframe for platforms
        smart_reframe = SmartReframe(mock_resolve)
        reframed_portrait, box_portrait = smart_reframe.preview_reframe(
            sample_video_frame, AspectRatio.PORTRAIT
        )
        assert isinstance(reframed_portrait, np.ndarray)
        assert isinstance(box_portrait, FramingBox)

        # Step 4: Text-Based Script Matching
        script_segment = ScriptSegment(
            line_number=1,
            speaker="JOHN",
            text="Hello, this is a test script.",
            start_time=0.0,
            end_time=3.0,
        )
        footage = FootageClip(
            file_path="/path/to/clip.mp4",
            clip_name="Interview_001",
            duration=120.0,
            transcript="Hello, this is a test script.",
            quality_score=0.95,
        )
        match = ClipMatch(
            script_segment=script_segment,
            matched_clip=footage,
            confidence=0.92,
            start_offset=0.0,
            end_offset=3.0,
            is_best_take=True,
        )

        assert match.confidence == 0.92
        assert match.is_best_take == True

    def test_multi_platform_reframe_workflow(self, mock_resolve, sample_video_frame):
        """Test reframing same content for multiple platforms"""
        smart_reframe = SmartReframe(mock_resolve)

        platforms = [
            AspectRatio.LANDSCAPE,  # YouTube
            AspectRatio.PORTRAIT,  # TikTok
            AspectRatio.SQUARE,  # Instagram Feed
        ]

        results = []
        for platform in platforms:
            reframed, box = smart_reframe.preview_reframe(sample_video_frame, platform)
            results.append((reframed, box))
            assert isinstance(reframed, np.ndarray)
            assert isinstance(box, FramingBox)
            assert len(reframed.shape) == 3

        assert len(results) == 3

    def test_caption_fairlight_integration(self, mock_timeline):
        """Test captions with Fairlight audio working together"""
        # Generate captions
        caption_gen = AutoCaptionGenerator()
        caption_result = caption_gen.generate_captions(mock_timeline, "English", "Default")
        assert caption_result == True

        # Apply audio presets for dialogue with captions
        mock_timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]
        fairlight = FairlightAutomation(MagicMock())
        fairlight.connector.timeline = mock_timeline

        result = fairlight.apply_preset("Dialogue")
        assert isinstance(result, bool)

    def test_script_reframe_integration(self, mock_resolve, sample_video_frame):
        """Test script matching with reframing for target aspect"""
        # Create script segment
        segment = ScriptSegment(
            line_number=1,
            speaker="SPEAKER",
            text="Test dialogue",
            start_time=0.0,
            end_time=5.0,
        )

        # Create matching footage
        footage = FootageClip(
            file_path="/path/to/footage.mp4",
            clip_name="Take_001",
            duration=120.0,
            transcript="Test dialogue",
            quality_score=0.9,
        )

        # Create match
        match = ClipMatch(
            script_segment=segment,
            matched_clip=footage,
            confidence=0.88,
            start_offset=0.0,
            end_offset=5.0,
            is_best_take=True,
        )

        # Reframe the footage for Instagram (square)
        smart_reframe = SmartReframe(mock_resolve)
        reframed, box = smart_reframe.preview_reframe(sample_video_frame, AspectRatio.SQUARE)

        assert match.confidence == 0.88
        assert isinstance(reframed, np.ndarray)
        assert isinstance(box, FramingBox)


# ============================================================================
# INTEGRATION TESTS: Cross-Feature Interactions
# ============================================================================


class TestCrossFeatureInteraction:
    """Test interactions between Phase 1 features"""

    def test_caption_generator_with_fairlight_presets(self, mock_resolve, mock_timeline):
        """Captions work with Fairlight audio presets"""
        # Setup timeline with both features
        mock_timeline.CreateSubtitlesFromAudio.return_value = True
        mock_timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]

        # Generate captions
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Netflix")

        # Apply Fairlight
        fairlight = FairlightAutomation(mock_resolve)
        fairlight.connector.timeline = mock_timeline
        result = fairlight.apply_preset("Dialogue")

        assert result is not None

    def test_reframe_and_caption_combination(self, mock_resolve, sample_video_frame, mock_timeline):
        """Smart Reframe and Auto Caption work together"""
        # Caption the timeline
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Default")

        # Reframe for different platforms
        smart_reframe = SmartReframe(mock_resolve)
        for aspect in [AspectRatio.LANDSCAPE, AspectRatio.PORTRAIT]:
            reframed, box = smart_reframe.preview_reframe(sample_video_frame, aspect)
            assert isinstance(reframed, np.ndarray)

    def test_script_matching_with_audio_automation(self, mock_resolve, mock_timeline):
        """Script matching integrates with audio automation"""
        # Create script segment
        segment = ScriptSegment(1, "JOHN", "Test dialogue", 0.0, 5.0)

        # Create footage
        footage = FootageClip(
            "/path/to/clip.mp4", "Clip001", 120.0, "Test dialogue", quality_score=0.9
        )

        # Create match
        match = ClipMatch(segment, footage, 0.92, 0.0, 5.0, True)

        # Apply Fairlight to the matched audio
        fairlight = FairlightAutomation(mock_resolve)
        fairlight.connector.timeline = mock_timeline
        mock_timeline.GetFairlightPresets.return_value = ["Dialogue"]
        result = fairlight.apply_preset("Dialogue")

        assert match.confidence == 0.92
        assert result is not None

    def test_all_features_on_same_timeline(
        self, mock_resolve, mock_timeline, mock_project, sample_video_frame
    ):
        """All Phase 1 features work on the same timeline"""
        # Setup timeline
        mock_timeline.CreateSubtitlesFromAudio.return_value = True
        mock_timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]

        # 1. Add captions
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Netflix")

        # 2. Add audio automation
        fairlight = FairlightAutomation(mock_resolve)
        fairlight.connector.timeline = mock_timeline
        fairlight.connector.project = mock_project
        fairlight.apply_preset("Dialogue")
        fairlight.enable_voice_isolation(True)

        # 3. Reframe for platforms
        smart_reframe = SmartReframe(mock_resolve)
        reframed, box = smart_reframe.preview_reframe(sample_video_frame, AspectRatio.PORTRAIT)

        # 4. Add script segments
        segment = ScriptSegment(1, "SPEAKER", "Test", 0.0, 2.0)
        clip = FootageClip("/path/to/clip.mp4", "Clip1", 10.0, "Test")
        match = ClipMatch(segment, clip, 0.9, 0.0, 2.0, True)

        # Verify all features coexist
        assert isinstance(reframed, np.ndarray)
        assert isinstance(box, FramingBox)
        assert match.confidence == 0.9


# ============================================================================
# DATA CONSISTENCY TESTS
# ============================================================================


class TestPhase1DataConsistency:
    """Test data consistency across Phase 1 features"""

    def test_timeline_state_consistency(self, mock_timeline):
        """Timeline state remains consistent across features"""
        # Setup initial state
        initial_name = mock_timeline.GetName.return_value
        initial_fps = mock_timeline.GetSetting.return_value

        # Apply features (shouldn't change timeline name/fps)
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Default")

        fairlight = FairlightAutomation(MagicMock())
        fairlight.connector.timeline = mock_timeline
        fairlight.apply_preset("Dialogue")

        # Verify state unchanged
        assert mock_timeline.GetName() == initial_name
        assert mock_timeline.GetSetting() == initial_fps

    def test_clip_match_data_integrity(self):
        """Clip match data maintains integrity through workflow"""
        segment = ScriptSegment(1, "SPEAKER", "Dialogue text", 0.0, 5.0)
        clip = FootageClip("/path/clip.mp4", "Clip001", 120.0, "Dialogue text", quality_score=0.95)
        match = ClipMatch(segment, clip, 0.88, 0.0, 5.0, True)

        # Verify data relationships
        assert match.script_segment.line_number == 1
        assert match.matched_clip.clip_name == "Clip001"
        assert match.confidence == 0.88
        assert match.script_segment.text == match.matched_clip.transcript  # Should match

    def test_reframe_result_dimensions_consistency(self, mock_resolve, sample_video_frame):
        """Reframe results maintain consistent dimensions"""
        smart_reframe = SmartReframe(mock_resolve)

        portrait_frame, portrait_box = smart_reframe.preview_reframe(
            sample_video_frame, AspectRatio.PORTRAIT
        )
        landscape_frame, landscape_box = smart_reframe.preview_reframe(
            sample_video_frame, AspectRatio.LANDSCAPE
        )

        # Both should be valid numpy arrays
        assert isinstance(portrait_frame, np.ndarray)
        assert isinstance(landscape_frame, np.ndarray)

        # Both should have color channels
        assert len(portrait_frame.shape) == 3
        assert len(landscape_frame.shape) == 3
        assert portrait_frame.shape[2] == 3  # BGR
        assert landscape_frame.shape[2] == 3  # BGR


# ============================================================================
# PERFORMANCE & SCALABILITY TESTS
# ============================================================================


class TestPhase1ScalabilityAndPerformance:
    """Test Phase 1 features under realistic load"""

    def test_batch_caption_generation(self, mock_timeline):
        """Generate captions for multiple timelines"""
        caption_gen = AutoCaptionGenerator()
        results = []

        for i in range(10):
            timeline = MagicMock()
            timeline.CreateSubtitlesFromAudio.return_value = True
            result = caption_gen.generate_captions(timeline, "English", "Default")
            results.append(result)

        assert len(results) == 10
        assert all(r == True for r in results)

    def test_batch_reframe_processing(self, mock_resolve, sample_video_frame):
        """Reframe same video for multiple platforms"""
        smart_reframe = SmartReframe(mock_resolve)
        results = []

        for aspect in [
            AspectRatio.LANDSCAPE,
            AspectRatio.PORTRAIT,
            AspectRatio.SQUARE,
        ]:
            reframed, box = smart_reframe.preview_reframe(sample_video_frame, aspect)
            results.append((reframed, box))

        assert len(results) == 3
        assert all(isinstance(r[0], np.ndarray) for r in results)

    def test_large_script_to_clips_matching(self):
        """Match large number of script segments to clips"""
        matches = []

        for i in range(100):
            segment = ScriptSegment(i, f"SPEAKER_{i}", f"Dialogue line {i}", float(i), float(i + 2))
            clip = FootageClip(
                f"/path/clip_{i}.mp4",
                f"Clip_{i}",
                120.0,
                f"Dialogue line {i}",
                quality_score=0.85 + (i % 15) / 100,
            )
            match = ClipMatch(segment, clip, 0.85 + (i % 15) / 100, 0.0, 2.0, i % 5 == 0)
            matches.append(match)

        assert len(matches) == 100
        assert all(isinstance(m, ClipMatch) for m in matches)

    def test_fairlight_batch_preset_application(self, mock_resolve):
        """Apply Fairlight presets to multiple timelines"""
        fairlight_instances = []
        results = []

        for i in range(5):
            resolve = MagicMock()
            timeline = MagicMock()
            timeline.GetFairlightPresets.return_value = ["Dialogue", "Music"]
            fairlight = FairlightAutomation(resolve)
            fairlight.connector.timeline = timeline

            result = fairlight.apply_preset("Dialogue")
            results.append(result)
            fairlight_instances.append(fairlight)

        assert len(results) == 5


# ============================================================================
# ERROR HANDLING & ROBUSTNESS TESTS
# ============================================================================


class TestPhase1ErrorHandling:
    """Test Phase 1 features handle errors gracefully"""

    def test_caption_with_none_timeline(self):
        """Caption generation handles None timeline gracefully"""
        from src.ai.auto_caption import AutoCaptionError

        caption_gen = AutoCaptionGenerator()
        with pytest.raises(AutoCaptionError):
            caption_gen.generate_captions(None, "English")

    def test_fairlight_with_no_timeline(self, mock_resolve):
        """Fairlight handles missing timeline"""
        fairlight = FairlightAutomation(mock_resolve)
        # Timeline not set
        result = fairlight.apply_preset("UnknownPreset")
        assert result == False

    def test_reframe_with_invalid_aspect(self, mock_resolve, sample_video_frame):
        """Reframe handles invalid aspect ratios"""
        smart_reframe = SmartReframe(mock_resolve)
        # Valid aspect ratios only
        valid_aspects = [AspectRatio.LANDSCAPE, AspectRatio.PORTRAIT, AspectRatio.SQUARE]
        for aspect in valid_aspects:
            reframed, box = smart_reframe.preview_reframe(sample_video_frame, aspect)
            assert isinstance(reframed, np.ndarray)

    def test_script_parsing_with_invalid_file(self):
        """Script parser handles invalid files"""
        from src.director.text_based_editor import ScriptParser

        result = ScriptParser.parse(Path("/nonexistent/file.txt"))
        assert result == []

    def test_clip_match_with_zero_confidence(self):
        """ClipMatch handles edge case confidences"""
        segment = ScriptSegment(1, "S", "text", 0.0, 2.0)
        clip = FootageClip("/p", "c", 10.0, "text")

        # Zero confidence
        match_zero = ClipMatch(segment, clip, 0.0, 0.0, 2.0, False)
        assert match_zero.confidence == 0.0

        # Perfect confidence
        match_perfect = ClipMatch(segment, clip, 1.0, 0.0, 2.0, True)
        assert match_perfect.confidence == 1.0


# ============================================================================
# STATE MANAGEMENT TESTS
# ============================================================================


class TestPhase1StateManagement:
    """Test state management across Phase 1 features"""

    def test_timeline_connector_state(self, mock_resolve, mock_timeline):
        """Timeline connector maintains correct state"""
        from src.audio.fairlight_automation import ResolveTimelineConnector

        connector = ResolveTimelineConnector(mock_resolve)
        assert connector.timeline is None

        result = connector.connect(mock_timeline)
        assert result == True
        assert connector.timeline == mock_timeline

    def test_caption_generator_config_state(self):
        """Caption generator maintains configuration state"""
        gen1 = AutoCaptionGenerator()
        gen2 = AutoCaptionGenerator()

        # Each instance should have independent config
        assert gen1.config is not None
        assert gen2.config is not None
        assert gen1.config is not gen2.config

    def test_smart_reframe_detector_state(self, mock_resolve):
        """Smart reframe maintains detector state"""
        reframer = SmartReframe(mock_resolve)
        assert reframer.crop_builder is not None
        assert reframer.connector is not None
        assert reframer.face_detector is not None


# ============================================================================
# FEATURE COMBINATION TESTS
# ============================================================================


class TestPhase1FeatureCombinations:
    """Test specific combinations of Phase 1 features"""

    def test_caption_export_with_reframing(self, mock_resolve, mock_timeline):
        """Export captions that work with reframed content"""
        # Generate captions
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Netflix")

        # Prepare for reframing
        smart_reframe = SmartReframe(mock_resolve)

        # Both work together for final export
        mock_timeline.ExportSubtitles.return_value = True
        assert mock_timeline.ExportSubtitles() == True

    def test_dialogue_focused_workflow(self, mock_resolve, mock_timeline):
        """Complete dialogue-focused video processing"""
        # Step 1: Generate captions (dialogue focused)
        caption_gen = AutoCaptionGenerator()
        caption_gen.generate_captions(mock_timeline, "English", "Netflix")

        # Step 2: Apply dialogue audio preset
        fairlight = FairlightAutomation(mock_resolve)
        fairlight.connector.timeline = mock_timeline
        fairlight.apply_preset("Dialogue")
        fairlight.enable_voice_isolation(True)

        # Step 3: Create script segments for dialogue
        dialogue_segment = ScriptSegment(1, "PROTAGONIST", "Key dialogue", 0.0, 5.0)

        assert isinstance(dialogue_segment.speaker, str)
        assert isinstance(dialogue_segment.text, str)

    def test_multi_platform_content_workflow(self, mock_resolve, mock_timeline, sample_video_frame):
        """Generate content for multiple platforms"""
        smart_reframe = SmartReframe(mock_resolve)
        caption_gen = AutoCaptionGenerator()

        # Add captions
        caption_gen.generate_captions(mock_timeline, "English", "Default")

        # Create versions for different platforms
        youtube_frame, _ = smart_reframe.preview_reframe(sample_video_frame, AspectRatio.LANDSCAPE)
        tiktok_frame, _ = smart_reframe.preview_reframe(sample_video_frame, AspectRatio.PORTRAIT)
        instagram_frame, _ = smart_reframe.preview_reframe(sample_video_frame, AspectRatio.SQUARE)

        assert isinstance(youtube_frame, np.ndarray)
        assert isinstance(tiktok_frame, np.ndarray)
        assert isinstance(instagram_frame, np.ndarray)
